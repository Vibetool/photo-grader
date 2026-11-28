# 训练字符分类网络。增强全部在 GPU(MPS) 上做；最后一步“裁外接框→等比缩进 20 框→24x24、2x2 超采样双线性”
# 必须和浏览器端 engine.js 里的 normalizeCrop 完全一致。
import argparse, json, math, os, struct, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data')
dev = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')

N_DIG, N_HAN = 10, 16
NC = N_DIG + N_HAN + 1
IN = 24      # 网络输入边长
BOXN = 20    # 字被等比缩放进的框


class Net(nn.Module):
    """conv5x5/s2 → conv3x3/s2 → fc → fc，全部 BN+ReLU。导出时把 BN 折进卷积。"""

    def __init__(self, c1=12, c2=24, h=64):
        super().__init__()
        self.c1, self.c2, self.h = c1, c2, h
        self.conv1 = nn.Conv2d(1, c1, 5, 2, 2, bias=False); self.bn1 = nn.BatchNorm2d(c1)
        self.conv2 = nn.Conv2d(c1, c2, 3, 2, 1, bias=False); self.bn2 = nn.BatchNorm2d(c2)
        self.fc1 = nn.Linear(c2 * 36, h, bias=False); self.bn3 = nn.BatchNorm1d(h)
        self.drop = nn.Dropout(0.15)
        self.fc2 = nn.Linear(h, NC)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.fc1(x.flatten(1))))
        return self.fc2(self.drop(x))

    def macs(self):
        return 144 * self.c1 * 25 + 36 * self.c2 * self.c1 * 9 + self.c2 * 36 * self.h + self.h * NC


def normalize_crop(binimg, jitter=0.0):
    """binimg: B×1×H×W 的 0/1 图。按每张的外接框等比缩进 20 框，输出 B×1×24×24。
    采样点：输出像素 (ox,oy) 的 4 个子采样点 ox+0.25/0.75；源坐标 = 框中心 + (s-12)*(L/20)。"""
    B, _, H, W = binimg.shape
    m = binimg[:, 0] > 0.5
    rows, cols = m.any(2), m.any(1)
    ar_h = torch.arange(H, device=binimg.device).float()
    ar_w = torch.arange(W, device=binimg.device).float()
    big = 1e6
    y0 = torch.where(rows, ar_h, big).min(1).values; y1 = torch.where(rows, ar_h, -big).max(1).values
    x0 = torch.where(cols, ar_w, big).min(1).values; x1 = torch.where(cols, ar_w, -big).max(1).values
    empty = y1 < y0
    y0 = torch.where(empty, torch.zeros_like(y0), y0); y1 = torch.where(empty, torch.full_like(y1, H - 1), y1)
    x0 = torch.where(empty, torch.zeros_like(x0), x0); x1 = torch.where(empty, torch.full_like(x1, W - 1), x1)
    cx, cy = (x0 + x1 + 1) / 2, (y0 + y1 + 1) / 2
    L = torch.maximum(x1 - x0 + 1, y1 - y0 + 1)
    sc = L / BOXN
    if jitter > 0:
        sc = sc * (1 + jitter * (torch.rand(B, device=sc.device) * 2 - 1) * 0.5)
        cx = cx + jitter * (torch.rand(B, device=sc.device) * 2 - 1) * L * 0.04
        cy = cy + jitter * (torch.rand(B, device=sc.device) * 2 - 1) * L * 0.04
    s = (torch.arange(IN * 2, device=binimg.device).float() + 0.5) / 2   # 子采样点（24 空间）
    sx = cx[:, None] + (s[None] - IN / 2) * sc[:, None]     # 源像素边坐标
    sy = cy[:, None] + (s[None] - IN / 2) * sc[:, None]
    gx = sx / W * 2 - 1
    gy = sy / H * 2 - 1
    grid = torch.stack([gx[:, None, :].expand(B, IN * 2, IN * 2), gy[:, :, None].expand(B, IN * 2, IN * 2)], -1)
    out = F.grid_sample(binimg, grid, mode='bilinear', padding_mode='zeros', align_corners=False)
    return F.avg_pool2d(out, 2)


def augment(x, strong=True, return_bin=False):
    """x: B×1×48×48 float 墨迹(0..1)。返回 B×1×24×24 网络输入。
    流程：48 分辨率二值化 → 几何形变 → 笔画加粗/断笔 → 缩到“自然字号”S → 再二值化 → 裁框归一化。"""
    B = x.shape[0]
    d = x.device
    x = (x > 0.25).float()
    if strong == 'print':
        rot = (torch.rand(B, device=d) * 2 - 1) * math.radians(5)
        sh = (torch.rand(B, device=d) * 2 - 1) * 0.1
        asp = torch.exp((torch.rand(B, device=d) * 2 - 1) * 0.1)
        zoom = 0.88 + torch.rand(B, device=d) * 0.08
        c, s_ = torch.cos(rot), torch.sin(rot)
        theta = torch.stack([torch.stack([c / asp, -s_ + sh, torch.zeros_like(c)], -1),
                             torch.stack([s_ / asp, c, torch.zeros_like(c)], -1)], 1) / zoom[:, None, None]
        x = (F.grid_sample(x, F.affine_grid(theta, x.shape, align_corners=False), mode='bilinear', padding_mode='zeros', align_corners=False) > 0.45).float()
        r = torch.rand(B, 1, 1, 1, device=d)
        x = torch.where(r < 0.3, F.max_pool2d(x, 3, 1, 1), torch.where(r > 0.9, -F.max_pool2d(-x, 3, 1, 1), x))
        # 邻字残片：从另一个样本取一条竖条贴到左/右边缘（模拟切分位置偏一点）
        sl = torch.rand(B, device=d) < 0.3
        other = x[torch.randperm(B, device=d)]
        cols = x[:, 0].amax(1) > 0
        ar = torch.arange(48, device=d).float()
        x0 = torch.where(cols, ar, 1e6).min(1).values; x1 = torch.where(cols, ar, -1e6).max(1).values
        wdt = (x1 - x0 + 1).clamp(min=1)
        sw = (0.06 + torch.rand(B, device=d) * 0.12) * wdt
        left = torch.rand(B, device=d) < 0.5
        gap = 1 + torch.rand(B, device=d) * 2
        lo = torch.where(left, x0 - gap - sw, x1 + gap); hi = lo + sw
        band = (ar[None] >= lo[:, None]) & (ar[None] < hi[:, None]) & sl[:, None]
        x = torch.maximum(x, other * band[:, None, None, :].float())
        S = int(torch.randint(14, 41, (1,)).item())
        thr = 0.25 + torch.rand(B, 1, 1, 1, device=d) * 0.3
    elif strong:
        rot = (torch.rand(B, device=d) * 2 - 1) * math.radians(14)
        sh = (torch.rand(B, device=d) * 2 - 1) * 0.32
        asp = torch.exp((torch.rand(B, device=d) * 2 - 1) * 0.28)
        zoom = 0.86 + torch.rand(B, device=d) * 0.1
        c, s_ = torch.cos(rot), torch.sin(rot)
        a11 = c / asp; a12 = -s_ + sh; a21 = s_ / asp; a22 = c
        theta = torch.stack([torch.stack([a11, a12, torch.zeros_like(c)], -1),
                             torch.stack([a21, a22, torch.zeros_like(c)], -1)], 1) / zoom[:, None, None]
        grid = F.affine_grid(theta, x.shape, align_corners=False)
        disp = torch.randn(B, 2, 5, 5, device=d) * (0.035 * torch.rand(B, 1, 1, 1, device=d))
        disp = F.interpolate(disp, size=(48, 48), mode='bicubic', align_corners=False).permute(0, 2, 3, 1)
        x = (F.grid_sample(x, grid + disp, mode='bilinear', padding_mode='zeros', align_corners=False) > 0.45).float()
        r = torch.rand(B, 1, 1, 1, device=d)
        x = torch.where(r < 0.2, F.max_pool2d(x, 3, 1, 1), x)          # 加粗
        er = (torch.rand(B, device=d) < 0.12)                            # 断笔
        ex = (torch.rand(B, device=d) * 40).long(); ey = (torch.rand(B, device=d) * 40).long()
        yy = torch.arange(48, device=d)[None, :, None]; xx = torch.arange(48, device=d)[None, None, :]
        mask = (yy >= ey[:, None, None]) & (yy < ey[:, None, None] + 3) & (xx >= ex[:, None, None]) & (xx < ex[:, None, None] + 3) & er[:, None, None]
        x = x.masked_fill(mask[:, None], 0)
        S = int(torch.randint(20, 41, (1,)).item())
        thr = 0.2 + torch.rand(B, 1, 1, 1, device=d) * 0.3
    else:
        S, thr = 28, 0.35
    C = max(8, round(48 * S / 42))
    r = 48 / C
    if r > 1.3:   # MPS 不支持非整数倍 area 缩放：先盒式模糊再双线性
        k = int(round(r)) | 1
        x = F.avg_pool2d(x, k, 1, k // 2, count_include_pad=False)
    x = F.interpolate(x, size=(C, C), mode='bilinear', align_corners=False)
    x = (x > thr).float()
    if return_bin:
        return x
    return normalize_crop(x, jitter=0.5 if strong == 'print' else 1.0 if strong else 0.0)


NO_FRAG = [1, N_DIG + 1, N_DIG + 2, N_DIG + 3, 8]   # 1、一、二、三、8：竖切一半还像本字（或像 3），不做碎块负样本


def make_negatives(xb, y, n_merge, n_frag):
    """xb: B×1×C×C 自然字号二值图。返回 (merge 负样本, 碎块负样本) 的 24x24 输入，都标“其它”。
    合并：两个字并排（间距 -0.15C~0.3C），模拟切分时把相邻两字当成一个；碎块：竖切 35%~65%，模拟把一个字切开。"""
    B, _, C, _ = xb.shape
    d = xb.device
    outs = []
    if n_merge:
        i = torch.randint(0, B, (n_merge,), device=d); j = torch.randint(0, B, (n_merge,), device=d)
        g = int(torch.randint(int(-0.15 * C), int(0.3 * C) + 1, (1,)).item())
        W = 2 * C + max(g, 0)
        canvas = torch.zeros(n_merge, 1, C, W + C, device=d)
        canvas[..., :C] = xb[i]
        off = C + g
        canvas[..., off:off + C] = torch.maximum(canvas[..., off:off + C], xb[j])
        m = normalize_crop(canvas)
        # 太扁的（一一并排）还像“一”，不要
        hs = (canvas[:, 0].amax(2) > 0).sum(1).float(); ws = (canvas[:, 0].amax(1) > 0).sum(1).float()
        keep = (hs / ws.clamp(min=1)) > 0.25
        outs.append(m[keep])
    if n_frag:
        ok = torch.ones(B, dtype=torch.bool, device=d)
        for c in NO_FRAG: ok &= y != c
        ok &= y != NC - 1
        idx = torch.nonzero(ok).flatten()
        if len(idx):
            idx = idx[torch.randint(0, len(idx), (n_frag,), device=d)]
            f = xb[idx].clone()
            cols = f[:, 0].amax(1) > 0                     # n×C
            ar = torch.arange(C, device=d).float()
            x0 = torch.where(cols, ar, 1e6).min(1).values; x1 = torch.where(cols, ar, -1e6).max(1).values
            wdt = (x1 - x0 + 1).clamp(min=1)
            frac = 0.35 + torch.rand(n_frag, device=d) * 0.3
            left = torch.rand(n_frag, device=d) < 0.5
            cut = torch.where(left, x0 + frac * wdt, x1 + 1 - frac * wdt)
            keepm = torch.where(left[:, None], ar[None] < cut[:, None], ar[None] >= cut[:, None])
            f = f * keepm[:, None, None, :].float()
            hs = (f[:, 0].amax(2) > 0).sum(1).float(); ws = (f[:, 0].amax(1) > 0).sum(1).float()
            keep = ((ws / hs.clamp(min=1)) > 0.3) & (f.flatten(1).sum(1) > 3)
            outs.append(normalize_crop(f[keep]))
    return torch.cat(outs, 0) if outs else None


def load():
    z = np.load(os.path.join(DATA, 'chars48.npz'))
    return z['X'], z['Y'].astype(np.int64), z['W'], z['S']


def sampling_weights(Y, W, S):
    w = np.zeros(len(Y), np.float64)
    tr = S == 0
    src = np.where(W >= 0, 0, -W)   # 0 casia, 1 mnist, 2 cmnist, 3 han fonts, 4 latin fonts
    for c in range(NC):
        if c < N_DIG:
            mix = {0: 0.45, 1: 0.35, 3: 0.1, 4: 0.1}
            cw = 1.0
        elif c < N_DIG + N_HAN:
            mix = {0: 0.8, 3: 0.2}
            cw = 1.0
        else:
            mix = {0: 0.6, 3: 0.25, 4: 0.15}
            cw = 2.0
        for s, frac in mix.items():
            m = tr & (Y == c) & (src == s)
            n = m.sum()
            if n:
                w[m] = cw * frac / n
    return w / w.sum()


@torch.no_grad()
def evaluate(model, X, Y, idx, bs=2048):
    model.eval()
    preds_m, preds_full = [], []
    for i in range(0, len(idx), bs):
        j = idx[i:i + bs]
        x = torch.from_numpy(X[j]).to(dev).float().div(255)[:, None]
        logit = model(augment(x, strong=False))
        y = torch.from_numpy(Y[j]).to(dev)
        preds_full.append(logit.argmax(1).cpu())
        # 按上下文屏蔽：数字样本只在数字里选，汉字样本只在汉字里选
        lm = logit.clone()
        isd = (y < N_DIG)[:, None]
        cls = torch.arange(NC, device=dev)[None]
        allowed = torch.where(isd, cls < N_DIG, (cls >= N_DIG) & (cls < N_DIG + N_HAN))
        lm[~allowed] = -1e9
        preds_m.append(lm.argmax(1).cpu())
    pm = torch.cat(preds_m).numpy(); pf = torch.cat(preds_full).numpy()
    y = Y[idx]
    return (pm == y).mean(), (pf == y).mean(), pm


def export(model, path):
    """把 BN 折进权重，写成 float32 小端二进制 + json 头。"""
    model.eval()
    def fold(conv_w, bn):
        s = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        return conv_w * s.view(-1, *([1] * (conv_w.dim() - 1))), bn.bias - bn.running_mean * s
    w1, b1 = fold(model.conv1.weight, model.bn1)
    w2, b2 = fold(model.conv2.weight, model.bn2)
    w3, b3 = fold(model.fc1.weight, model.bn3)
    w4, b4 = model.fc2.weight, model.fc2.bias
    # fc1 输入按 PyTorch 的 (c,y,x) 展平；JS 端也用 c*36+y*6+x
    tensors = [w1, b1, w2, b2, w3, b3, w4, b4]
    arrs = [t.detach().cpu().float().numpy().ravel() for t in tensors]
    meta = {'c1': model.c1, 'c2': model.c2, 'h': model.h, 'nc': NC, 'in': IN, 'box': BOXN,
            'sizes': [len(a) for a in arrs]}
    blob = np.concatenate(arrs).astype('<f4').tobytes()
    with open(path, 'wb') as f:
        hj = json.dumps(meta).encode()
        f.write(struct.pack('<I', len(hj))); f.write(hj); f.write(blob)
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--c1', type=int, default=12); ap.add_argument('--c2', type=int, default=24)
    ap.add_argument('--h', type=int, default=64)
    ap.add_argument('--epochs', type=int, default=30); ap.add_argument('--per_epoch', type=int, default=200000)
    ap.add_argument('--bs', type=int, default=512); ap.add_argument('--lr', type=float, default=4e-3)
    ap.add_argument('--neg', type=float, default=0.2)
    ap.add_argument('--print_only', action='store_true')   # 每批额外加入的合并/碎块负样本比例
    ap.add_argument('--out', default=os.path.join(ROOT, 'model', 'chars.bin'))
    a = ap.parse_args()
    torch.manual_seed(0); np.random.seed(0)
    X, Y, W, S = load()
    print('data', X.shape, 'device', dev, flush=True)
    p = sampling_weights(Y, W, S)
    if a.print_only:
        p = np.where((W == -3) | (W == -4), 1.0, 0.0)
        for c in range(NC):
            m = (p > 0) & (Y == c)
            if m.sum(): p[m] = (2.0 if c == NC - 1 else 1.0) / m.sum()
        p = p / p.sum()
    Xg = torch.from_numpy(X).to(dev)
    model = Net(a.c1, a.c2, a.h).to(dev)
    print('MACs/char', model.macs(), 'params', sum(q.numel() for q in model.parameters()), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * (a.per_epoch // a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.15)
    val_idx = np.nonzero((S == 1) & (Y < NC - 1))[0]
    src = np.where(W >= 0, 0, -W)
    test_sets = {
        'casia_test_dig': np.nonzero((S == 2) & (src == 0) & (Y < N_DIG))[0],
        'casia_test_han': np.nonzero((S == 2) & (src == 0) & (Y >= N_DIG) & (Y < N_DIG + N_HAN))[0],
        'mnist_test': np.nonzero((S == 2) & (src == 1))[0],
        'cmnist_ext': np.nonzero((S == 2) & (src == 2))[0],
    }
    best = 0
    t0 = time.time()
    for ep in range(a.epochs):
        model.train()
        idx = np.random.choice(len(Y), a.per_epoch, p=p)
        tot, n = 0.0, 0
        for i in range(0, a.per_epoch - a.bs + 1, a.bs):
            j = torch.from_numpy(idx[i:i + a.bs]).to(dev)
            x = Xg[j].float().div(255)[:, None]
            y = torch.from_numpy(Y[idx[i:i + a.bs]]).to(dev)
            xb = augment(x, strong='print' if a.print_only else True, return_bin=True)
            inp = normalize_crop(xb, jitter=0.5 if a.print_only else 1.0)
            if a.neg > 0:
                nm = int(a.bs * a.neg * (1.0 if a.print_only else 0.55)); nf = 0 if a.print_only else int(a.bs * a.neg * 0.45)
                neg = make_negatives(xb, y, nm, nf)
                if neg is not None and len(neg):
                    inp = torch.cat([inp, neg], 0)
                    y = torch.cat([y, torch.full((len(neg),), NC - 1, device=dev, dtype=y.dtype)])
            loss = F.cross_entropy(model(inp), y, label_smoothing=0.05)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            tot += loss.item(); n += 1
        vm, vf, _ = evaluate(model, X, Y, val_idx)
        msg = f'ep {ep} loss {tot / n:.4f} val masked {vm:.4f} full {vf:.4f}  {time.time() - t0:.0f}s'
        if ep == a.epochs - 1 or ep % 5 == 4:
            msg += '  | ' + ' '.join(f'{k} {evaluate(model, X, Y, v)[0]:.4f}' for k, v in test_sets.items() if len(v))
        print(msg, flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    torch.save(model.state_dict(), a.out.replace('.bin', '.pt'))
    meta = export(model, a.out)
    print('exported', a.out, meta)
    # 打印汉字测试集的混淆情况
    _, _, pm = evaluate(model, X, Y, test_sets['casia_test_han'])
    y = Y[test_sets['casia_test_han']]
    from collections import Counter
    names = list('0123456789零一二三四五六七八九十百千万亿两@')
    conf = Counter((names[t], names[q]) for t, q in zip(y, pm) if t != q)
    print('top confusions (true→pred):', conf.most_common(15))


if __name__ == '__main__':
    main()
