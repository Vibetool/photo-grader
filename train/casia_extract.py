# 从 CASIA HWDB 的 parquet 分块里只抽出我们要的字，存成小 pickle，然后删掉原分块
import sys, os, pickle, random
import pyarrow.parquet as pq
TARGET = set('零一二三四五六七八九十百千万亿两')
DIG = {f'{d}\x00': str(d) for d in range(10)}
RELEVANT_OTHER = set('读作写出填空题目下面横线上数字的是和得多少个位级（）():.,，。、；;-—=+')
src, dst, chunk_id = sys.argv[1], sys.argv[2], int(sys.argv[3])
t = pq.read_table(src)
labels = t.column('label').to_pylist()
imgs = t.column('image').to_pylist()
rng = random.Random(chunk_id)
out = []
first_pos = {}
writer = 0
for i, l in enumerate(labels):
    # 每个书写者把整套字写一遍，标签重复出现时说明换人了
    if l in first_pos:
        writer += 1
        first_pos = {}
    first_pos[l] = i
    lab = DIG.get(l, l.rstrip('\x00'))
    if l in TARGET or l in DIG:
        out.append((lab, imgs[i], chunk_id * 100 + writer))
    elif lab in RELEVANT_OTHER or rng.random() < 0.012:
        out.append(('@' + lab, imgs[i], chunk_id * 100 + writer))
pickle.dump(out, open(dst, 'wb'))
os.remove(src)
print(chunk_id, len(out))
