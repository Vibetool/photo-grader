# 把所有来源（CASIA 手写、MNIST、中文 MNIST、系统字体）统一成 48x48 的“墨迹图”：
# 亮=墨迹，等比缩放进 42 像素的框并居中。增强和最终归一化在训练时于 GPU 上做。
import glob, gzip, io, json, os, pickle, random, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data')
CANVAS, BOX = 48, 42

DIGITS = '0123456789'
HAN = '零一二三四五六七八九十百千万亿两'
CLASSES = list(DIGITS) + list(HAN) + ['@']   # '@' = 其它字符（读、作、括号、题号……）
CIDX = {c: i for i, c in enumerate(CLASSES)}
# 和数字/汉字数字几乎同形的字不能当“其它”类，否则会和真类别打架
CONFUSABLE = set('〇○Oo。.·-—－_=＝+＋xX×乂丨|lI/／\\人入儿几干于土士工王玉方力刀口日白丙雨西乙已己巳乞匕七十千')


def fit(ink):
    """ink: float/uint8 2D，亮=墨迹。裁到外接框，等比缩放进 BOX，居中放进 CANVAS。"""
    a = np.asarray(ink, dtype=np.float32)
    if a.max() <= 0:
        return None
    a = a / a.max()
    ys, xs = np.nonzero(a > 0.2)
    if len(ys) == 0:
        return None
    a = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = a.shape
    s = BOX / max(h, w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    im = Image.fromarray((a * 255).astype(np.uint8)).resize((nw, nh), Image.BOX if s < 1 else Image.BILINEAR)
    out = np.zeros((CANVAS, CANVAS), np.uint8)
    y0, x0 = (CANVAS - nh) // 2, (CANVAS - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = np.asarray(im)
    return out


def load_casia():
    items = []   # (img, cls, writer, split)
    for p in sorted(glob.glob(os.path.join(DATA, 'casia', '*.pkl'))):
        for lab, b, w in pickle.load(open(p, 'rb')):
            if lab.startswith('@') and lab[1:] in CONFUSABLE:
                continue
            cls = CIDX['@'] if lab.startswith('@') else CIDX[lab]
            a = fit(np.array(Image.open(io.BytesIO(b)).convert('L')))
            if a is None:
                continue
            chunk = w // 100
            # 1.0 测试集（1001~1010）留作测试；1.0 的 150~166 号块做验证；其余（含 HWDB1.1 的 2000+/3000+）训练
            split = 'test' if 1000 <= chunk < 2000 else ('val' if 150 <= chunk < 1000 else 'train')
            items.append((a, cls, w, split))
    return items


def load_mnist():
    def imgs(f):
        d = gzip.open(f).read()
        return np.frombuffer(d, np.uint8, offset=16).reshape(-1, 28, 28)

    def labs(f):
        return np.frombuffer(gzip.open(f).read(), np.uint8, offset=8)
    out = []
    for pre, split in (('train', 'train'), ('t10k', 'test')):
        X = imgs(os.path.join(DATA, 'mnist', f'{pre}-images-idx3-ubyte.gz'))
        Y = labs(os.path.join(DATA, 'mnist', f'{pre}-labels-idx1-ubyte.gz'))
        for i, (x, y) in enumerate(zip(X, Y)):
            a = fit(x)
            if a is not None:
                # MNIST 训练集里取最后 5000 做验证
                s = split if split == 'test' else ('val' if i >= 55000 else 'train')
                out.append((a, int(y), -1, s))
    return out


def load_cmnist():
    out = []
    for ch in HAN:
        d = os.path.join(DATA, 'cmnist', ch)
        if not os.path.isdir(d):
            continue
        for f in os.listdir(d):
            a = fit(np.array(Image.open(os.path.join(d, f)).convert('L')))
            if a is not None:
                out.append((a, CIDX[ch], -2, 'test'))
    return out


PRINT_OTHER = list('读作写出填空题目下面横线上数字的是和得多少个位级读法写法第页班姓名分') + \
    list('()（）,:：;；、，?？') + list('ABCDabcd')

LATIN_FONTS = ['Helvetica', 'Arial', 'Times', 'Courier', 'Georgia', 'Verdana', 'Menlo', 'Avenir', 'Futura',
               'GillSans', 'Optima', 'Palatino', 'Baskerville', 'Didot', 'Chalkboard', 'MarkerFelt', 'Noteworthy',
               'Bradley Hand', 'Chalkduster', 'Comic Sans', 'Trebuchet', 'Tahoma', 'American Typewriter', 'Rockwell',
               'Arial Black', 'Arial Narrow', 'Courier New', 'Times New Roman', 'Cochin', 'Hoefler', 'SF',
               'Geneva', 'Monaco', 'Lucida', 'Charter', 'Seravek', 'Superclarendon', 'Phosphate', 'Impact',
               'Andale', 'Big Caslon', 'Copperplate', 'Kefa', 'Skia', 'Herculanum', 'Papyrus', 'Savoye', 'Snell',
               'Trattatello', 'Apple Chancery', 'Brush Script', 'Luminari', 'Microsoft Sans', 'STIX', 'New York']
SKIP = ('LastResort', 'Bitmap', 'Interface', 'Symbol', 'Webdings', 'Wingdings', 'Braille', 'Emoji', 'Zapf',
        'Dingbat', 'Ornament', 'Keyboard')


def font_list():
    from fontTools.ttLib import TTCollection, TTFont
    paths = glob.glob('/System/Library/AssetsV2/com_apple_MobileAsset_Font8/*/AssetData/*') + \
        glob.glob('/System/Library/Fonts/*.tt?') + glob.glob('/System/Library/Fonts/*.otf') + \
        glob.glob('/System/Library/Fonts/Supplemental/*') + glob.glob('/Library/Fonts/*')
    han, latin = [], []
    for p in sorted(set(paths)):
        try:
            fs = TTCollection(p, lazy=True).fonts if p.lower().endswith('.ttc') else [TTFont(p, lazy=True)]
        except Exception:
            continue
        for i, f in enumerate(fs):
            try:
                cmap = f.getBestCmap() or {}
                name = f['name'].getDebugName(4) or ''
            except Exception:
                continue
            if any(s in name for s in SKIP):
                continue
            if all(ord(c) in cmap for c in HAN + DIGITS):
                han.append((p, i, name, cmap))
            elif all(ord(c) in cmap for c in DIGITS) and any(name.replace(' ', '').lower().startswith(l.replace(' ', '').lower()) for l in LATIN_FONTS):
                latin.append((p, i, name, cmap))
    return han, latin


def render(fontpath, idx, ch, size=96):
    try:
        f = ImageFont.truetype(fontpath, size, index=idx)
        im = Image.new('L', (size * 2, size * 2), 0)
        ImageDraw.Draw(im).text((size // 2, size // 4), ch, font=f, fill=255)
    except OSError:
        return None
    return fit(np.array(im))


def load_fonts():
    han, latin = font_list()
    print('fonts: han', len(han), 'latin', len(latin), file=sys.stderr)
    out = []
    for p, i, name, cmap in han:
        for ch in DIGITS + HAN:
            a = render(p, i, ch)
            if a is not None:
                out.append((a, CIDX[ch], -3, 'train'))
        for ch in PRINT_OTHER:
            if ord(ch) in cmap:
                a = render(p, i, ch)
                if a is not None:
                    out.append((a, CIDX['@'], -3, 'train'))
    for p, i, name, cmap in latin:
        for ch in DIGITS:
            a = render(p, i, ch)
            if a is not None:
                out.append((a, CIDX[ch], -4, 'train'))
        for ch in '()[],:;?ABCDabcd':
            if ord(ch) in cmap:
                a = render(p, i, ch)
                if a is not None:
                    out.append((a, CIDX['@'], -4, 'train'))
    json.dump([n for _, _, n, _ in han] + ['--'] + [n for _, _, n, _ in latin],
              open(os.path.join(DATA, 'fonts_used.json'), 'w'), ensure_ascii=False, indent=0)
    return out


if __name__ == '__main__':
    allitems = []
    for name, fn in (('casia', load_casia), ('mnist', load_mnist), ('cmnist', load_cmnist), ('fonts', load_fonts)):
        it = fn()
        print(name, len(it), file=sys.stderr)
        allitems += it
    X = np.stack([a for a, _, _, _ in allitems])
    Y = np.array([c for _, c, _, _ in allitems], np.int16)
    W = np.array([w for _, _, w, _ in allitems], np.int32)
    S = np.array([{'train': 0, 'val': 1, 'test': 2}[s] for _, _, _, s in allitems], np.int8)
    np.savez_compressed(os.path.join(DATA, 'chars48.npz'), X=X, Y=Y, W=W, S=S, classes=np.array(CLASSES))
    for s, nm in enumerate(('train', 'val', 'test')):
        m = S == s
        print(nm, m.sum(), np.bincount(Y[m], minlength=len(CLASSES)).tolist(), file=sys.stderr)
