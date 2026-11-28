# 用合成测试集上导出的对齐特征拟合判定器（逻辑回归，带类别权重），打印权重供 engine.js 使用
import json, sys
import numpy as np
rows = json.load(open(sys.argv[1]))
rows = [r for r in rows if not r['exact']]          # 完全一致的直接判对，不参与拟合
keys = ['margin', 'marginPerChar', 'minLp', 'nLow', 'lenDiff']
X = np.array([[r[k] for k in keys] for r in rows], float)
y = np.array([r['y'] for r in rows], float)
print('样本', len(y), '其中写对的', int(y.sum()))
mu, sd = X.mean(0), X.std(0) + 1e-6
Z = (X - mu) / sd
w = np.zeros(Z.shape[1]); b = 0.0
cw = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0   # 写错被判对的代价倍数
sw = np.where(y == 0, cw, 1.0)
for it in range(20000):
    p = 1 / (1 + np.exp(-(Z @ w + b)))
    g = (p - y) * sw
    w -= 0.05 * (Z.T @ g / len(y) + 1e-3 * w); b -= 0.05 * g.mean()
pred = (Z @ w + b) > 0
print('拟合集：写对判对', int((pred & (y == 1)).sum()), '/', int(y.sum()), ' 写错误判对', int((pred & (y == 0)).sum()), '/', int((y == 0).sum()))
W = w / sd; B = b - (w * mu / sd).sum()
out = {'b': round(float(B), 4), **{k: round(float(v), 4) for k, v in zip(keys, W)}}
print(json.dumps(out))
