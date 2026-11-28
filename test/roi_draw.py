import json
from PIL import Image, ImageDraw
import os
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out') + '/'   # 调试输出目录 test/out/（不进版本库）
os.makedirs(OUT, exist_ok=True)
d = json.load(open(OUT + 'roidbg.json'))
ims = []
for i, R in enumerate(d['rois']):
    im = Image.new('L', (R['W'], R['H'])); im.putdata([v * 255 for v in R['bin']])
    im = im.convert('RGB').resize((R['W'] * 3, R['H'] * 3), Image.NEAREST)
    dr = ImageDraw.Draw(im)
    for dec in d['decs']:
        if dec['roi'] != i: continue
        for p in dec['prims']: dr.rectangle([p[0]*3, p[1]*3, p[2]*3-1, p[3]*3-1], outline=(90, 90, 255), width=1)
        for c in dec['chars']: dr.rectangle([c[0]*3, c[1]*3-2, c[2]*3-1, c[3]*3+1], outline=(255, 60, 60), width=2)
    ims.append(im)
W = max(i.width for i in ims); H = sum(i.height + 6 for i in ims)
out = Image.new('RGB', (W, H), (40, 40, 40)); y = 0
for im in ims: out.paste(im, (0, y)); y += im.height + 6
out.thumbnail((1600, 1600)); out.save(OUT + 'roidbg.png')
