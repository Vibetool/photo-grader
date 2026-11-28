import json, sys
from PIL import Image, ImageDraw
import os
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out') + '/'   # 调试输出目录 test/out/（不进版本库）
os.makedirs(OUT, exist_ok=True)
name = sys.argv[1]
d = json.load(open(OUT + 'dbg.json'))
im = Image.open(f'test/pages/{name}.jpg').convert('RGB')
dr = ImageDraw.Draw(im)
for x0, y0, x1, y1 in d['lines']:
    dr.line([(x0, y0), (x1, y1)], fill=(255, 0, 255), width=5)
for q in d['questions']:
    col = (0, 180, 0) if q['correct'] else (230, 0, 0)
    for b in q['ans']:
        dr.rectangle([min(b[0], b[2]), min(b[1], b[3]), max(b[0], b[2]), max(b[1], b[3])], outline=col, width=3)
    for b in q['q']:
        dr.rectangle([min(b[0], b[2]), min(b[1], b[3]), max(b[0], b[2]), max(b[1], b[3])], outline=(0, 120, 255), width=2)
gt = json.load(open(f'test/pages/{name}.json'))
for g in gt['questions']:
    x0, y0, x1, y1 = g['line_img']
    dr.line([(x0, y0 + 8), (x1, y1 + 8)], fill=(255, 160, 0), width=3)
im.thumbnail((1400, 1400))
im.save(OUT + 'dbg.jpg', quality=85)
