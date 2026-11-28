# 生成合成测试照片：印刷题目 + CASIA 测试集书写者（训练没见过）的真实手写字拼成答案 + 模拟手机拍照。
# 每张图同时输出 .jpg（给浏览器）、.pgm（同一张 JPEG 解码后的灰度，给 Node 测试）、.json（标准答案）。
import glob, io, json, math, os, pickle, random, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'train'))
OUT = os.path.join(ROOT, 'test', os.environ.get('OUTDIR', 'pages'))
HAN = '零一二三四五六七八九十百千万亿两'

FONT_DIR = '/System/Library/AssetsV2/com_apple_MobileAsset_Font8'
PRINT_FONTS = [('/System/Library/Fonts/Supplemental/Songti.ttc', 6), ('/System/Library/Fonts/Hiragino Sans GB.ttc', 0),
               ('/System/Library/Fonts/STHeiti Light.ttc', 1)] + \
    [(p, 0) for p in glob.glob(FONT_DIR + '/*/AssetData/Kaiti.ttc')] + \
    [(p, 3) for p in glob.glob(FONT_DIR + '/*/AssetData/PingFang.ttc')]


# ---------- 读法（和 src/numerals.js 同一套规则） ----------
def reading(num, liang=False):
    D = '零一二三四五六七八九'; U = ['', '十', '百', '千']; G = ['', '万', '亿']
    s = str(int(num))
    groups = []
    i = len(s)
    while i > 0:
        groups.insert(0, s[max(0, i - 4):i].rjust(4, '0')); i -= 4
    out = []; pending = False; started = False
    for gi, g in enumerate(groups):
        gidx = len(groups) - 1 - gi
        lastnz = max([p for p, c in enumerate(g) if c != '0'], default=-1)
        nz = sum(c != '0' for c in g)
        anyd = False
        for p in range(4):
            d = int(g[p]); unit = 3 - p
            if d == 0:
                if started and (p < lastnz or lastnz < 0): pending = True
                continue
            if pending: out.append('零'); pending = False
            ch = D[d]
            if liang and d == 2 and (unit >= 2 or (unit == 0 and gidx > 0 and nz == 1)): ch = '两'
            out.append(ch)
            if unit: out.append(U[unit])
            started = True; anyd = True
        if anyd and gidx > 0: out.append(G[gidx])
    r = ''.join(out)
    if r.startswith('一十'): r = r[1:]
    return r


def accepted(num):
    a = {reading(num), reading(num, True)}
    # 混用两/二的情况
    s = reading(num)
    idx = [i for i, c in enumerate(s) if c == '二']
    for mask in range(1 << len(idx)):
        t = list(s)
        for b, i in enumerate(idx):
            if mask >> b & 1: t[i] = '两'
        a.add(''.join(t))
    full = reading(num, True)
    return {x for x in a if all(c1 == c2 or {c1, c2} == {'二', '两'} for c1, c2 in zip(x, full)) and len(x) == len(full)} | {reading(num)}


def rand_number(rng, lo=5, hi=11):
    n = rng.randint(lo, hi)
    ds = [str(rng.randint(1, 9))]
    for _ in range(n - 1):
        ds.append('0' if rng.random() < 0.35 else str(rng.randint(1, 9)))
    return ''.join(ds)


def mutate_reading(num, rng):
    good = accepted(num)
    s = reading(num, rng.random() < 0.3)
    for _ in range(50):
        t = list(s)
        op = rng.choice(['dropzero', 'addzero', 'digit', 'dropunit', 'othernum', 'othernum'])
        if op == 'dropzero' and '零' in t:
            t.remove('零')
        elif op == 'addzero':
            t.insert(rng.randint(1, len(t) - 1), '零')
        elif op == 'digit':
            ids = [i for i, c in enumerate(t) if c in '一二三四五六七八九']
            if ids:
                i = rng.choice(ids); t[i] = rng.choice([c for c in '一二三四五六七八九' if c != t[i]])
        elif op == 'dropunit':
            ids = [i for i, c in enumerate(t) if c in '十百千万亿']
            if ids: del t[rng.choice(ids)]
        else:
            d = list(num); i = rng.randrange(len(d))
            d[i] = rng.choice([c for c in '0123456789' if c != d[i]]) if i else str(rng.randint(1, 9))
            t = list(reading(''.join(d)))
        t = ''.join(t)
        if t and t not in good:
            return t
    return None


def mutate_digits(num, rng):
    for _ in range(50):
        d = list(num)
        op = rng.choice(['dropzero', 'addzero', 'digit', 'swap'])
        if op == 'dropzero' and '0' in d:
            d.remove('0')
        elif op == 'addzero':
            d.insert(rng.randint(1, len(d)), '0')
        elif op == 'digit':
            i = rng.randrange(len(d)); d[i] = rng.choice([c for c in '0123456789' if c != d[i]])
        elif op == 'swap' and len(d) > 2:
            i = rng.randrange(1, len(d) - 1); d[i], d[i + 1] = d[i + 1], d[i]
        t = ''.join(d)
        if t != num and not t.startswith('0'):
            return t
    return None


# ---------- 手写字库：按书写者分组（CASIA 1.0 测试集 + MNIST 测试集数字） ----------
def load_writers():
    writers = {}
    for p in sorted(glob.glob(os.path.join(ROOT, 'data', 'casia', 'handwrite-1.0-test_*.pkl'))):
        for lab, b, w in pickle.load(open(p, 'rb')):
            if lab.startswith('@'): continue
            a = 255 - np.array(Image.open(io.BytesIO(b)).convert('L'))   # 白底黑字
            a = np.asarray(Image.open(io.BytesIO(b)).convert('L')).astype(np.float32) / 255  # 亮=墨
            writers.setdefault(w, {}).setdefault(lab, []).append(a)
    ok = {w: d for w, d in writers.items() if all(c in d for c in HAN + '0123456789')}
    return list(ok.values())


def load_mnist_test():
    import gzip
    X = np.frombuffer(gzip.open(os.path.join(ROOT, 'data/mnist/t10k-images-idx3-ubyte.gz')).read(), np.uint8, offset=16).reshape(-1, 28, 28)
    Y = np.frombuffer(gzip.open(os.path.join(ROOT, 'data/mnist/t10k-labels-idx1-ubyte.gz')).read(), np.uint8, offset=8)
    by = {}
    for x, y in zip(X, Y):
        by.setdefault(str(y), []).append(x.astype(np.float32) / 255)
    return by


def tight(a):
    ys, xs = np.nonzero(a > 0.15)
    return a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def write_text(canvas_ink, text, x, y_line, Hh, writer, mnist, rng, digits=False):
    """把手写字串贴到 ink 画布（float，亮=墨）上，字底部大致落在 y_line 上方。返回写到的最右 x。"""
    if digits and mnist is not None and rng.random() < 0.5:
        src = lambda ch: rng.choice(mnist[ch])
    else:
        src = lambda ch: rng.choice(writer[ch])
    # 这个书写者“大字”的平均高度 → 缩放比例，保持一、二这类扁字的自然比例
    tall = [tight(writer[c][0]).shape[0] for c in ('千百万亿零四五六七八九' if not digits else '0123456789')]
    base = float(np.median(tall))
    slant = rng.uniform(-0.15, 0.15)
    drift = rng.uniform(-0.04, 0.04)
    cx = x
    for i, ch in enumerate(text):
        a = tight(src(ch))
        s = Hh / base * rng.uniform(0.85, 1.12) if not (digits and a.shape == (28, 28)) else Hh / 20
        if digits and a.shape[0] <= 28:
            s = Hh * rng.uniform(0.85, 1.1) / a.shape[0]
        im = Image.fromarray((a * 255).astype(np.uint8))
        nw, nh = max(1, int(a.shape[1] * s)), max(1, int(a.shape[0] * s))
        im = im.resize((nw, nh), Image.BILINEAR)
        im = im.transform((nw, nh), Image.AFFINE, (1, slant, -slant * nh / 2, 0, 1, 0), Image.BILINEAR)
        im = im.rotate(rng.uniform(-6, 6), Image.BILINEAR, expand=True)
        b = np.asarray(im).astype(np.float32) / 255
        h, w = b.shape
        base_y = y_line - rng.uniform(0.08, 0.2) * Hh + drift * (cx - x) + rng.uniform(-0.06, 0.06) * Hh
        if digits:
            top = base_y - h
        else:
            top = base_y - Hh / 2 - h / 2      # 汉字按格子居中，一、二自然落在中间
        top = int(round(top)); left = int(round(cx))
        H_, W_ = canvas_ink.shape
        y0, x0 = max(0, top), max(0, left)
        y1, x1 = min(H_, top + h), min(W_, left + w)
        if y1 > y0 and x1 > x0:
            canvas_ink[y0:y1, x0:x1] = np.maximum(canvas_ink[y0:y1, x0:x1], b[y0 - top:y1 - top, x0 - left:x1 - left])
        gap = rng.uniform(0.08, 0.4) * Hh
        if rng.random() < 0.08: gap = -rng.uniform(0.0, 0.12) * Hh    # 偶尔挨在一起
        cx += w + gap
    return cx


def make_page(rng, writers, mnist, idx):
    W, Hp = 1240, 1754
    paper = Image.new('L', (W, Hp), 255)
    d = ImageDraw.Draw(paper)
    fp, fi = rng.choice(PRINT_FONTS)
    fs = rng.randint(30, 40)
    font = ImageFont.truetype(fp, fs, index=fi)
    hand = np.zeros((Hp, W), np.float32)
    writer = rng.choice(writers)
    Hh = fs * rng.uniform(1.0, 1.45)
    qs = []
    y = 130
    d.text((80, 50), '读数和写数练习', font=ImageFont.truetype(fp, fs + 6, index=fi), fill=0)
    qn = 0
    while y < Hp - 220:
        qn += 1
        typ = rng.choice('AB')
        num = rand_number(rng)
        correct = rng.random() < 0.6
        blank = rng.random() < 0.05
        x = 80
        if typ == 'A':
            t = f'{qn}. {num} 读作'
            d.text((x, y), t, font=font, fill=0)
            tw = d.textlength(t, font=font)
            expect = reading(num, rng.random() < 0.3)
            written = expect if correct else mutate_reading(num, rng)
            if written is None: written, correct = expect, True
            lx0 = int(x + tw + fs * 0.4)
            # 答案太长就把字写小一点，别冲出横线（真实学生也会这样挤着写）
            Hq = min(Hh, (W - 80 - lx0) / (max(len(expect), len(written)) * 1.3))
            L = max(len(expect), len(written)) * Hq * 1.3 + 30
            lx1 = int(min(W - 60, lx0 + L))
            ly = int(y + fs * 1.15)
            d.line([(lx0, ly), (lx1, ly)], fill=0, width=rng.choice([1, 2, 2, 3]))
            if not blank:
                write_text(hand, written, lx0 + rng.uniform(0.1, 0.4) * Hq, ly, Hq, writer, None, rng)
            qs.append(dict(type='A', question=num, written='' if blank else written, correct=(not blank) and correct,
                           accepted=sorted(accepted(num)), line=[lx0, ly, lx1, ly]))
            y += int(max(fs * 1.15 + Hh * 1.3, fs * 2.6)) + rng.randint(20, 50)
        else:
            cn = reading(num, rng.random() < 0.5)
            t = f'{qn}. '
            d.text((x, y), t + cn, font=font, fill=0)
            x2 = x + d.textlength(t, font=font)
            twc = d.textlength(cn, font=font)
            written = num if correct else mutate_digits(num, rng)
            if written is None: written, correct = num, True
            ly = int(y + fs * 1.15 + Hh * 1.35)
            lx0 = int(x2 - rng.uniform(0, 0.5) * fs)
            lx1 = int(min(W - 60, max(x2 + twc, lx0 + len(written) * Hh * 0.8 + 40) + rng.uniform(0, 2) * fs))
            d.line([(lx0, ly), (lx1, ly)], fill=0, width=rng.choice([1, 2, 2, 3]))
            if not blank:
                write_text(hand, written, lx0 + rng.uniform(0.2, 1.0) * Hh, ly, Hh * 0.9, writer, mnist, rng, digits=True)
            qs.append(dict(type='B', question=cn, number=num, written='' if blank else written,
                           correct=(not blank) and correct, line=[lx0, ly, lx1, ly]))
            y = ly + int(fs * 0.9) + rng.randint(20, 50)
    # 合成：纸 × 笔迹（蓝/黑笔或铅笔）
    paper = np.asarray(paper).astype(np.float32) / 255
    pen = rng.choice([(0.15, 0.2, 0.55), (0.1, 0.1, 0.12), (0.35, 0.35, 0.38)])
    strength = rng.uniform(0.55, 0.95) if pen[0] == 0.35 else rng.uniform(0.8, 1.0)
    hand = np.clip(hand * strength, 0, 1)
    paper_rgb = np.stack([paper * c for c in (0.97, 0.96, 0.92)], -1)
    img = paper_rgb * (1 - hand[..., None]) + hand[..., None] * np.array(pen)[None, None]
    return img, qs, dict(font=os.path.basename(fp), fs=fs, Hh=Hh)


def photo(img, qs, rng):
    """模拟手机拍照：透视/旋转、缩放、光照不均、模糊、噪点、JPEG。"""
    H, W = img.shape[:2]
    out_long = rng.randint(1400, 3000)
    s = out_long / max(H, W) * rng.uniform(0.95, 1.1)
    oW, oH = int(W * out_long / max(H, W)), int(H * out_long / max(H, W))
    ang = math.radians(rng.uniform(-3, 3))
    j = 0.025
    src = np.array([[0, 0], [W, 0], [W, H], [0, H]], np.float64)
    dst = []
    cx, cy = oW / 2, oH / 2
    for (x, y) in src:
        x2 = (x - W / 2) * s * 0.92; y2 = (y - H / 2) * s * 0.92
        xr = x2 * math.cos(ang) - y2 * math.sin(ang) + cx + rng.uniform(-j, j) * oW
        yr = x2 * math.sin(ang) + y2 * math.cos(ang) + cy + rng.uniform(-j, j) * oH
        dst.append([xr, yr])
    dst = np.array(dst)
    Hm = homography(src, dst)
    Hinv = np.linalg.inv(Hm)
    pil = Image.fromarray((img * 255).astype(np.uint8))
    coeffs = (Hinv / Hinv[2, 2]).ravel()[:8]
    bg = tuple(int(v) for v in (rng.uniform(60, 120),) * 3)
    out = pil.transform((oW, oH), Image.PERSPECTIVE, tuple(coeffs), Image.BILINEAR, fillcolor=bg)
    a = np.asarray(out).astype(np.float32)
    # 光照：线性渐变 + 一块阴影
    yy, xx = np.mgrid[0:oH, 0:oW].astype(np.float32)
    g = 1 - rng.uniform(0, 0.3) * ((xx / oW) * rng.uniform(-1, 1) + (yy / oH) * rng.uniform(-1, 1) + 1) / 2
    sx, sy, sr = rng.uniform(0, oW), rng.uniform(0, oH), rng.uniform(0.2, 0.5) * oW
    g *= 1 - rng.uniform(0, 0.25) * np.exp(-((xx - sx) ** 2 + (yy - sy) ** 2) / (2 * sr * sr))
    a = a * g[..., None]
    out = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    out = out.filter(ImageFilter.GaussianBlur(rng.uniform(0.4, 1.3) * out_long / 2000))
    a = np.asarray(out).astype(np.float32) + np.random.default_rng(rng.randint(0, 1 << 30)).normal(0, rng.uniform(2, 6), (oH, oW, 3))
    out = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    for q in qs:
        x0, y0, x1, y1 = q['line']
        p0 = Hm @ np.array([x0, y0, 1.0]); p1 = Hm @ np.array([x1, y1, 1.0])
        q['line_img'] = [float(p0[0] / p0[2]), float(p0[1] / p0[2]), float(p1[0] / p1[2]), float(p1[1] / p1[2])]
    return out


def homography(src, dst):
    A = []
    for (x, y), (u, v) in zip(src, dst):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y, -u]); A.append([0, 0, 0, x, y, 1, -v * x, -v * y, -v])
    _, _, Vt = np.linalg.svd(np.array(A))
    return Vt[-1].reshape(3, 3)


if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    os.makedirs(OUT, exist_ok=True)
    rng = random.Random(seed)
    writers = load_writers()
    mnist = load_mnist_test()
    print('writers', len(writers))
    for i in range(n):
        img, qs, info = make_page(rng, writers, mnist, i)
        ph = photo(img, qs, rng)
        name = f'page_{seed}_{i:03d}'
        buf = io.BytesIO(); ph.save(buf, 'JPEG', quality=rng.randint(70, 90))
        open(os.path.join(OUT, name + '.jpg'), 'wb').write(buf.getvalue())
        g = Image.open(io.BytesIO(buf.getvalue())).convert('L')
        with open(os.path.join(OUT, name + '.pgm'), 'wb') as f:
            f.write(f'P5 {g.width} {g.height} 255\n'.encode()); f.write(g.tobytes())
        json.dump(dict(questions=qs, info=info, size=[ph.width, ph.height]), open(os.path.join(OUT, name + '.json'), 'w'), ensure_ascii=False)
        print(name, ph.size, len(qs), info['font'])
