// 拍照批改引擎：整页预处理（背景校正→墨迹图→找横线→估字高），然后逐题：
//   A 题型：横线左边是印刷数字 + “读作”，横线上是手写汉字读法
//   B 题型：横线上方是印刷汉字数字，横线上是手写阿拉伯数字
// 每题流程：沿横线取 ROI → 行程连通域 → 切分候选 → CNN 打分 → 动态规划解码 → 和标准答案做对齐验证
import { N_DIG, N_HAN, OTHER } from './nn.js';
import { acceptedReadings, canonicalReading, parseChinese, DEFAULT_RULES } from './numerals.js';

const now = () => (globalThis.performance ? performance.now() : Date.now());
let HN = 24;                   // ROI 归一化后印刷字的高度（像素）
const HAN = '零一二三四五六七八九十百千万亿两';
const NEG = -1e9;

// 每种模式允许的类别
const MASK = {
  dig: c => c < N_DIG,
  han: c => c >= N_DIG && c < N_DIG + N_HAN,
  pd: c => c < N_DIG || c === OTHER,
  ph: () => true,
};
// 切分参数：超过 maxW 才考虑切；只在深谷处切；超过 forceW 时没有深谷也在中间切一刀
const SPLIT = {
  han: { maxW: 0.9, forceW: 1.3 },
  dig: { maxW: 0.6, forceW: 0.85 },
  pd: { maxW: 0.85, forceW: 1.3 },
  ph: { maxW: 1.15, forceW: 1.7 },
};
const isPrint = mode => mode === 'pd' || mode === 'ph';
// 初始判定权重（等价于 margin < 2.5 且最差字概率 > 3%），之后由拟合结果替换
let DECISION_W = { b: 3.5, margin: -1, marginPerChar: 0, minLp: 0, nLow: 0, lenDiff: 0 };
const GARB_W = 0.7;
// 按类别的宽度先验（宽/行高），超出范围按距离扣分
function widthPenalty(cls, rw, mode) {
  let lo, hi;
  if (cls < N_DIG) { lo = cls === 1 ? 0.04 : 0.3; hi = isPrint(mode) ? 0.8 : 1.0; }
  else if (cls < N_DIG + N_HAN) {
    const ch = HAN[cls - N_DIG];
    lo = isPrint(mode) ? 0.6 : (ch === '一' || ch === '二' || ch === '三' ? 0.4 : 0.45);
    hi = isPrint(mode) ? 1.3 : (ch === '一' ? 1.9 : ch === '亿' || ch === '八' || ch === '零' ? 1.5 : 1.3);
  }
  else { lo = 0.12; hi = 1.4; }
  return rw < lo ? -6 * (lo - rw) / lo * 2 : rw > hi ? -6 * (rw - hi) : 0;
}
const clsChar = c => (c < N_DIG ? String(c) : c < N_DIG + N_HAN ? HAN[c - N_DIG] : '@');
const charCls = ch => (ch >= '0' && ch <= '9' ? +ch : N_DIG + HAN.indexOf(ch));

export class Grader {
  // clf: 一个分类器（手写印刷共用），或 { hand, print } 两个
  constructor(clf, opts = {}) {
    this.clfHand = clf.hand || clf;
    this.clfPrint = clf.print || clf.hand || clf;
    this.clf = this.clfHand;
    this.rules = { ...DEFAULT_RULES, ...(opts.rules || {}) };
    this.tau = opts.tau ?? 2.5;          // 自由解码比标准答案对齐最多高出多少（对数概率）仍判对
    this.minCharLogp = opts.minCharLogp ?? Math.log(0.03);
    this.split = { ...SPLIT, ...(opts.split || {}) };
    this.decisionW = opts.decisionW || null;
    if (opts.HN) HN = opts.HN;
    this.garbW = opts.garbW ?? GARB_W;
    this.hanMaxP = opts.hanMaxP ?? 3;
    this.hanMaxCW = opts.hanMaxCW ?? 1.5;
    this.cutJitter = opts.cutJitter ?? 0;
    this.lenRuleP = opts.lenRuleP ?? 0.6;
    this.lazyMerge = opts.lazyMerge ?? true;
    this.confP = opts.confP ?? 0.92;     // >0 时在切点两侧加备选切点（实测更差，默认关）
    this.maxRoiPix = 1 << 19;
    this.roi = new Uint8Array(this.maxRoiPix);
    this.roi32 = new Uint32Array(this.roi.buffer);
    const R = 1 << 17;
    this.rx0 = new Int32Array(R); this.rx1 = new Int32Array(R); this.ry = new Int32Array(R);
    this.rpar = new Int32Array(R); this.rcomp = new Int32Array(R); this.rorder = new Int32Array(R); this.rmax = new Uint8Array(R);
    this.colX = new Int32Array(1024); this.colY = new Float64Array(1024);
    this.thr = { lo: 0.5, hi: 0.5 };
    this.seg = new Int32Array(3 * 4096);      // classify 收集行程用（不够会自动加倍）       // thresholdRows 的结果（调用方立刻解构，复用安全）
    this.lastCalls = 0;
  }

  // 预热：让 JIT 先把判题要走的函数都编译好，用户的第一张照片就不会慢。
  // sample = {gray,w,h}：给一张真实作业照片（网页里是内置示例图）。除了它本身，还用它缩放 + 轻微旋转出的
  // 两个变体再判几轮：V8 记录对象结构时会区分“整数字段”和“小数字段”，示例图里碰巧全是整数的字段，
  // 换一张照片一出现小数，已经优化好的函数就会作废重编，新照片的前几题要 3~5ms。变体让这些字段在预热时就见过小数。
  // 这是个生成器：每 yield 一次是一小段（几毫秒到几十毫秒），网页里放在空闲时分段执行；warmup() 一口气跑完。
  *warmupSteps(sample = null, rounds = 30) {
    for (const clf of new Set([this.clfHand, this.clfPrint])) {
      for (let i = 0; i < 400; i++) clf.crop[i] = (i * 7919) % 5 === 0 ? 1 : 0;
      for (let i = 0; i < 300; i++) clf.runCrop(20, 20);
    }
    yield;
    const w = 400, h = 300, g = new Uint8Array(w * h).fill(235);
    for (let x = 60; x < 360; x++) for (let t = 0; t < 2; t++) g[(200 + t) * w + x] = 20;
    for (let c = 0; c < 8; c++) for (let y = 165; y < 192; y++) for (let x = 0; x < 3; x++) g[y * w + 80 + c * 30 + x] = 30;
    for (let r = 0; r < 3; r++) { this.gradePage(g, w, h); yield; }
    if (!sample) return;
    const plan = [[sample, rounds], [null, 0.83, 1.3, 10], [null, 1.17, -0.9, 10]];
    for (const step of plan) {
      let img = step[0];
      if (!img) { img = transformGray(sample, step[1], step[2]); yield; }
      const R = step[0] ? step[1] : step[3];
      // 整页预处理不算在每题耗时里，做两遍就够；逐题部分反复判
      let page = null;
      for (let r = 0; r < 2; r++) { page = this.preparePage(img.gray, img.w, img.h); yield; }
      for (let r = 0; r < R; r++) { for (const L of page.lines) this.gradeLine(page, L); yield; }
    }
  }

  warmup(sample = null, rounds = 30) { for (const _ of this.warmupSteps(sample, rounds)) { /* 一口气跑完 */ } }

  // ---------------- 整页 ----------------
  gradePage(gray, w, h) {
    const t0 = now();
    const page = this.preparePage(gray, w, h);
    const t1 = now();
    const questions = [];
    page.lines.forEach((line, li) => {
      const q = this.gradeLine(page, line);
      if (q) { q.li = li; questions.push(q); }
    });
    const t2 = now();
    return {
      questions, scale: page.scale, H: page.H, lines: page.lines,
      pageMs: t1 - t0, totalQuestionMs: t2 - t1, width: page.w, height: page.h,
    };
  }

  preparePage(gray, w, h) {
    let scale = 1;
    let pg = this.inkPage(gray, w, h);
    let H = this.estimateTextHeight(pg);
    // 字太大就整体缩小，让字高落在 ~30 像素，后面每题的计算量就和照片分辨率无关
    if (H > 28) {
      const f = H / 24;
      const g2 = downscale(gray, w, h, f);
      scale = g2.w / w;
      pg = this.inkPage(g2.data, g2.w, g2.h);
      H = this.estimateTextHeight(pg);
    }
    pg.H = Math.max(10, H);
    pg.scale = scale;
    pg.lines = this.findLines(pg);
    return pg;
  }

  inkPage(gray, w, h) {
    // 背景亮度：16x16 块最大值 → 3x3 取最大 → 3x3 平均 → 双线性放大
    const B = 16, gw = Math.ceil(w / B), gh = Math.ceil(h / B);
    const bm = new Float32Array(gw * gh);
    for (let y = 0; y < h; y++) {
      const row = y * w, by = (y / B) | 0;
      for (let x = 0; x < w; x++) {
        const v = gray[row + x], i = by * gw + ((x / B) | 0);
        if (v > bm[i]) bm[i] = v;
      }
    }
    const b2 = new Float32Array(gw * gh), b3 = new Float32Array(gw * gh);
    for (let y = 0; y < gh; y++) for (let x = 0; x < gw; x++) {
      let m = 0;
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
        const yy = y + dy, xx = x + dx;
        if (yy >= 0 && yy < gh && xx >= 0 && xx < gw && bm[yy * gw + xx] > m) m = bm[yy * gw + xx];
      }
      b2[y * gw + x] = m;
    }
    for (let y = 0; y < gh; y++) for (let x = 0; x < gw; x++) {
      let s = 0, n = 0;
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
        const yy = y + dy, xx = x + dx;
        if (yy >= 0 && yy < gh && xx >= 0 && xx < gw) { s += b2[yy * gw + xx]; n++; }
      }
      b3[y * gw + x] = s / n;
    }
    const ink = new Uint8Array(w * h);
    for (let y = 0; y < h; y++) {
      let fy = (y + 0.5) / B - 0.5; if (fy < 0) fy = 0; if (fy > gh - 1) fy = gh - 1;
      const y0 = fy | 0, y1 = Math.min(gh - 1, y0 + 1), wy = fy - y0;
      for (let x = 0; x < w; x++) {
        let fx = (x + 0.5) / B - 0.5; if (fx < 0) fx = 0; if (fx > gw - 1) fx = gw - 1;
        const x0 = fx | 0, x1 = Math.min(gw - 1, x0 + 1), wx = fx - x0;
        const bg = (b3[y0 * gw + x0] * (1 - wx) + b3[y0 * gw + x1] * wx) * (1 - wy) +
          (b3[y1 * gw + x0] * (1 - wx) + b3[y1 * gw + x1] * wx) * wy;
        const d = bg - gray[y * w + x];
        if (d > 0) { const v = (d * 255) / (bg > 60 ? bg : 60); ink[y * w + x] = v > 255 ? 255 : v; }
      }
    }
    return { ink, w, h };
  }

  estimateTextHeight(pg) {
    // 半分辨率二值图上的连通域高度，取 70 分位
    const { ink, w, h } = pg;
    const w2 = w >> 1, h2 = h >> 1;
    if (w2 * h2 > this.maxRoiPix) {
      // 超大图：再隔行采样
      return this._estimateTextHeightBig(pg);
    }
    const buf = this.roi;
    for (let y = 0; y < h2; y++) for (let x = 0; x < w2; x++) {
      const i = 2 * y * w + 2 * x;
      buf[y * w2 + x] = Math.max(ink[i], ink[i + 1], ink[i + w], ink[i + w + 1]);
    }
    const cc = this.labelRuns(buf, w2, h2, 70, 0, 1e9);
    const hs = [];
    for (const c of cc.comps) {
      const ch = c.y1 - c.y0, cw = c.x1 - c.x0;
      if (ch >= 3 && cw <= 3 * ch && c.area >= 6 && ch < h2 / 4) hs.push(ch);
    }
    if (hs.length < 5) return 24;
    hs.sort((a, b) => a - b);
    return hs[Math.floor(hs.length * 0.7)] * 2;
  }

  _estimateTextHeightBig(pg) {
    const { ink, w, h } = pg;
    const f = Math.ceil(Math.sqrt((w * h) / this.maxRoiPix));
    const w2 = Math.floor(w / f), h2 = Math.floor(h / f);
    for (let y = 0; y < h2; y++) for (let x = 0; x < w2; x++) this.roi[y * w2 + x] = ink[y * f * w + x * f];
    const cc = this.labelRuns(this.roi, w2, h2, 70, 0, 1e9);
    const hs = cc.comps.map(c => c.y1 - c.y0).filter(v => v >= 2).sort((a, b) => a - b);
    return hs.length < 5 ? 24 : hs[Math.floor(hs.length * 0.7)] * f;
  }

  // 横线：从长水平行程出发，逐列向两边追踪（允许倾斜和小断口）
  findLines(pg) {
    const { ink, w, h, H } = pg;
    const T = 32;
    const seedLen = Math.max(10, Math.round(1.2 * H));
    const minLen = 3.5 * H;
    const maxThick = Math.max(4, 0.3 * H);
    const maxGap = Math.max(3, Math.round(0.15 * H));
    const used = new Uint8Array(w * h);
    const lines = [];
    const at = (x, y) => (y >= 0 && y < h && ink[y * w + x] >= T);
    const trace = (xs, ys, dir) => {
      const pts = [];
      let yc = ys, x = xs, gap = 0, slope = 0;
      let lastX = xs, lastY = ys;
      while (true) {
        x += dir;
        if (x < 0 || x >= w) break;
        const yp = yc + slope * dir;
        const yi = Math.round(yp);
        let s = 0, n = 0;
        for (let d = -2; d <= 2; d++) if (at(x, yi + d)) { s += yi + d; n++; }
        if (!n) { if (++gap > maxGap) break; yc = yp; continue; }
        gap = 0;
        // 该列墨迹竖向厚度
        let up = yi, dn = yi;
        if (!at(x, yi)) { up = dn = Math.round(s / n); }
        while (up - 1 >= 0 && at(x, up - 1) && yi - up < H) up--;
        while (dn + 1 < h && at(x, dn + 1) && dn - yi < H) dn++;
        const thick = dn - up + 1;
        const c = thick <= maxThick ? (up + dn) / 2 : s / n;
        yc = yp * 0.7 + c * 0.3;
        pts.push(x, yc, thick);
        if (Math.abs(x - lastX) >= 8) { slope = slope * 0.6 + 0.4 * (yc - lastY) / (x - lastX) * dir; lastX = x; lastY = yc; }
      }
      return pts;
    };
    // 种子：相邻 3 行任一有墨就算“有”，这样倾斜的细线（每行只连续十几个像素）也能起步
    const on = (row, x) => ink[row - w + x] >= T || ink[row + x] >= T || ink[row + w + x] >= T;
    for (let y = 1; y < h - 1; y += 3) {
      const row = y * w;
      let x = 0;
      while (x < w) {
        if (!on(row, x)) { x++; continue; }
        const s = x;
        while (x < w && on(row, x)) x++;
        if (x - s < seedLen) continue;
        let xm = (s + x) >> 1;
        // 从种子中点所在列找到真正的墨迹行
        let ys = y;
        if (ink[row + xm] < T) ys = ink[row - w + xm] >= T ? y - 1 : y + 1;
        if (ink[ys * w + xm] < T) continue;
        if (used[ys * w + xm]) continue;
        const R = trace(xm, ys, 1), L = trace(xm, ys, -1);
        const pts = [];
        for (let i = L.length - 3; i >= 0; i -= 3) pts.push(L[i], L[i + 1], L[i + 2]);
        pts.push(xm, ys, 1);
        for (let i = 0; i < R.length; i += 3) pts.push(R[i], R[i + 1], R[i + 2]);
        const n = pts.length / 3;
        const x0 = pts[0], x1 = pts[pts.length - 3];
        // 标记已用，避免重复追踪
        for (let i = 0; i < pts.length; i += 3) {
          const yy = Math.round(pts[i + 1]);
          for (let d = -3; d <= 3; d++) if (yy + d >= 0 && yy + d < h) used[(yy + d) * w + pts[i]] = 1;
        }
        if (x1 - x0 < minLen) continue;
        const th = [];
        for (let i = 2; i < pts.length; i += 3) th.push(pts[i]);
        th.sort((a, b) => a - b);
        const medThick = th[th.length >> 1];
        const thinFrac = th.filter(t => t <= maxThick).length / th.length;
        if (medThick > maxThick || thinFrac < 0.55) continue;
        // 最小二乘直线 + 残差（只用细的点）
        let sx = 0, sy = 0, sxx = 0, sxy = 0, m = 0;
        for (let i = 0; i < pts.length; i += 3) {
          if (pts[i + 2] > maxThick) continue;
          const px = pts[i], py = pts[i + 1];
          sx += px; sy += py; sxx += px * px; sxy += px * py; m++;
        }
        const den = m * sxx - sx * sx;
        const b = den ? (m * sxy - sx * sy) / den : 0, a = (sy - b * sx) / m;
        let res = 0;
        for (let i = 0; i < pts.length; i += 3) if (pts[i + 2] <= maxThick) res += (pts[i + 1] - a - b * pts[i]) ** 2;
        res = Math.sqrt(res / m);
        if (res > 1.5 + 0.01 * (x1 - x0)) continue;
        // 真横线下面是白纸：纸张边缘/阴影交界的一侧是大片深色
        {
          let clean = 0, tot = 0;
          const off = Math.ceil(medThick / 2) + 3;
          for (let xx = Math.ceil(x0); xx < x1; xx += 4) {
            const yy = Math.round(a + b * xx) + off;
            if (yy >= h) continue;
            tot++;
            if (ink[yy * w + xx] < T && (yy + 2 >= h || ink[(yy + 2) * w + xx] < T)) clean++;
          }
          if (!tot || clean / tot < 0.7) continue;
        }
        lines.push({ x0, x1, a, b, thick: medThick, n });
      }
    }
    // 合并同一条线被断开的两段
    lines.sort((p, q) => p.x0 - q.x0);
    const merged = [];
    for (const L of lines) {
      const prev = merged.find(M => L.x0 - M.x1 < 1.5 * H &&
        Math.abs((M.a + M.b * Math.min(M.x1, L.x0)) - (L.a + L.b * Math.min(M.x1, L.x0))) < 0.25 * H);
      if (prev) { prev.x1 = Math.max(prev.x1, L.x1); }
      else merged.push({ ...L });
    }
    // 按阅读顺序：先行后列
    merged.sort((p, q) => {
      const yp = p.a + p.b * p.x0, yq = q.a + q.b * q.x0;
      return Math.abs(yp - yq) > H ? yp - yq : p.x0 - q.x0;
    });
    return merged;
  }

  // ---------------- 逐题 ----------------
  gradeLine(page, line) {
    const t0 = now();
    this.lastCalls = 0;
    const H = page.H;
    const k = HN / H;
    let res = null;
    // 1) 左侧有印刷数字 → A
    const sameRow = page.lines.filter(L => L !== line && L.x1 < line.x0 && Math.abs((L.a + L.b * L.x1) - (line.a + line.b * L.x1)) < 0.8 * H);
    const leftLimit = Math.max(0, ...sameRow.map(L => L.x1 + 2), line.x0 - 14 * H);
    const left = this.sampleROI(page, line, leftLimit, line.x0 - 1, -0.45 * H, 1.9 * H, k, false);
    if (left) {
      const comps = left.comps.filter(c => (c.y1 - c.y0) < 2.2 * HN && (c.x1 - c.x0) < 4 * HN);
      const band = this.lowestBand(left, comps, 0.3 * HN);
      if (band.length) {
        const dec = this.decode(left, band, 'pd');
        const num = extractRightDigitRun(dec, left.W);
        if (num) res = { type: 'A', question: num.digits, qRoi: left, qChars: dec.chars.slice(num.from, num.to + 1), qConf: num.minP };
        if (res) res.qRaw = dec.chars.map(c => c.ch + (c.p < 0.8 ? '(' + c.p.toFixed(2) + ')' : '')).join('');
      }
    }
    // 2) 上方有印刷汉字数字 → B
    let up = null, ansDec = null;
    if (!res) {
      up = this.sampleROI(page, line, line.x0 - 2 * H, line.x1 + 3.5 * H, 0, 3.8 * H, k, true, false, true);
      if (up) {
        const inX = c => c.x1 > 1.8 * HN && c.x0 < up.W - 3.3 * HN;
        // ① 用答案区自己的阈值（滞后）标注：铅笔淡字也看得见，据此找题目/答案分界并先把答案识别掉
        const ccA = this.labelAnswer(up, up.H - 1.7 * HN, up.H);
        const split = this.splitQuestionAnswer(up, ccA.comps.filter(c => (c.x1 - c.x0) < 5 * HN && inX(c)));
        if (split) {
          const V = split.valley;
          if (split.answer) {
            const aComps = [];
            for (const c of ccA.comps) {
              if (c.x1 - c.x0 >= 4 * HN || c.y1 <= V) continue;
              const v = c.y0 < V - 1 ? this.clipComp(c, V, 1e9, 200000 + aComps.length) : c;
              if (v && (v.x0 + v.x1) / 2 > 1.7 * HN && (v.x0 + v.x1) / 2 < up.W - 3.2 * HN) aComps.push(v);
            }
            ansDec = this.answerDecode(up, aComps, 'dig');
          } else ansDec = this.answerDecode(up, [], 'dig');
          // ② 正常阈值重新标注，读分界线以上的印刷题目
          const ccQ = this.labelRuns(this.roi, up.W, up.H, up.T, Math.ceil(0.35 * HN), 2.5 * HN, 6 * HN, 0,
            Math.max(0, Math.floor(split.qTop - 0.3 * HN)), Math.min(up.H, Math.ceil(V + 0.6 * HN)));
          const qComps = [];
          for (const c of ccQ.comps) {
            if (c.x1 - c.x0 >= 5 * HN) continue;
            const v = c.y1 > V + 1 ? (c.y0 < V - 1 ? this.clipComp(c, -1e9, V, 100000 + qComps.length) : null) : c;
            if (v && (v.y0 + v.y1) / 2 >= split.qTop && v.y1 - v.y0 < 2.2 * HN) qComps.push(v);
          }
          const dec = this.decode(up, qComps, 'ph');
          const chain = extractHanChain(dec, 1.8 * HN, up.W - 3.5 * HN);
          const n = chain && parseChinese(chain.text);
          if (n) {
            res = { type: 'B', question: chain.text, number: n, qRoi: up, qChars: chain.chars, qConf: chain.minP,
              qRaw: dec.chars.map(c => c.ch + (c.p < 0.8 ? '(' + c.p.toFixed(2) + ')' : '')).join('') };
          }
        }
      }
    }
    if (!res) return null;

    // 3) 读答案
    let ans, roi;
    if (res.type === 'A') {
      roi = this.sampleROI(page, line, line.x0 - 0.5 * H, line.x1 + 0.6 * H, 0, 2.3 * H, k, true, false, true);
      roi.comps = this.labelAnswer(roi, roi.H - 1.9 * HN, roi.H).comps;
      const x0 = 0.5 * HN, x1 = roi.W - 0.3 * HN;
      const comps = roi.comps.filter(c => (c.x0 + c.x1) / 2 >= x0 && (c.x0 + c.x1) / 2 <= x1 && (c.x1 - c.x0) < 4 * HN && c.x1 > x0 + 0.25 * HN);
      const band = this.lowestBand(roi, comps, 0.45 * HN, true);
      ans = this.decide(this.answerDecode(roi, band, 'han'), acceptedReadings(res.question, this.rules), 'han');
      res.expected = canonicalReading(res.question);
      res.accepted = acceptedReadings(res.question, this.rules);
    } else {
      roi = up;
      ans = this.decide(ansDec, [res.number], 'dig');
      res.expected = res.number;
      res.accepted = [res.number];
    }
    res.answer = ans.text;
    res.correct = ans.correct;
    res.blank = ans.blank;
    res.margin = ans.margin; res.nPrims = ans.nPrims; res.feats = ans.feats;
    res.ansChars = ans.chars;
    res.lowConfidence = !!ans.lowConf;          // 识别结果与答案不完全一致，但对齐分数接近 → 判对，提醒复核
    res.questionUnsure = res.qConf < 0.6;       // 印刷题目有字没认准
    res.line = { x0: line.x0, x1: line.x1, y0: line.a + line.b * line.x0, y1: line.a + line.b * line.x1 };
    res.calls = this.lastCalls;
    // 把字符框换回整页坐标
    res.ansBoxes = ans.chars.map(c => roi.toPage(c.x0, c.y0, c.x1, c.y1));
    res.qBoxes = res.qChars.map(c => res.qRoi.toPage(c.x0, c.y0, c.x1, c.y1));
    delete res.qRoi; delete res.qChars;
    res.ms = now() - t0;
    return res;
  }

  // 沿横线取 ROI（行方向跟着横线的斜率走），v 是离横线中心向上的距离（整页像素）
  sampleROI(page, line, xa, xb, va, vb, k, above, hyst = false, noLabel = false) {
    const { ink, w, h } = page;
    xa = Math.max(0, xa); xb = Math.min(w - 1, xb);
    if (xb - xa < 2) return null;
    if (above) va = Math.max(va, line.thick / 2 + 1);
    const W = Math.ceil((xb - xa) * k), Hh = Math.ceil((vb - va) * k);
    if (W * Hh > this.maxRoiPix || W < 2 || Hh < 2) return null;
    const buf = this.roi;
    const inv = 1 / k;
    // 自适应阈值：墨迹值的 90 分位 × 0.4，限制在 [40, 90]
    const hist = new Uint32Array(256);
    if (this.colX.length < W) { this.colX = new Int32Array(W * 2); this.colY = new Float64Array(W * 2); }
    const colX = this.colX, colY = this.colY;
    { let x = xa + 0.5 * inv; for (let c = 0; c < W; c++, x += inv) { colX[c] = x | 0; colY[c] = line.a + line.b * x; } }
    for (let r = 0; r < Hh; r++) {
      const v = vb - (r + 0.5) * inv;
      const row = r * W;
      for (let c = 0; c < W; c++) {
        const yy = (colY[c] - v) | 0;
        const val = yy >= 0 && yy < h ? ink[yy * w + colX[c]] : 0;
        buf[row + c] = val;
        hist[val]++;
      }
    }
    let tot = 0;
    for (let i = 32; i < 256; i++) tot += hist[i];
    let T = 60;
    if (tot > 20) {
      let acc = 0, p90 = 255;
      for (let i = 255; i >= 32; i--) { acc += hist[i]; if (acc >= tot * 0.1) { p90 = i; break; } }
      T = Math.min(60, Math.max(32, p90 * 0.33));
    }
    const bottomRows = above ? Math.ceil(0.35 * HN) : 0;
    const cc = noLabel ? { comps: [] } : hyst ? this.labelRuns(buf, W, Hh, Math.max(24, 0.55 * T), bottomRows, above ? 2.5 * HN : 1e9, 6 * HN, T)
      : this.labelRuns(buf, W, Hh, T, bottomRows, above ? 2.5 * HN : 1e9, 6 * HN);
    if (this.debugRois) { const bin = new Uint8Array(W * Hh); for (let i = 0; i < W * Hh; i++) bin[i] = buf[i] >= T ? 1 : 0; cc.bin = bin; this.debugRois.push(cc); }
    const a = line.a, b = line.b;
    cc.W = W; cc.H = Hh; cc.T = T;
    cc.toPage = (x0, y0, x1, y1) => {
      const px0 = xa + x0 * inv, px1 = xa + x1 * inv;
      return [px0, a + b * px0 - (vb - y0 * inv), px1, a + b * px1 - (vb - y1 * inv)];
    };
    return cc;
  }

  // 只用 ROI 的 [y0,y1) 行统计阈值。高阈值 = 墨迹 90 分位 × 0.33（铅笔淡字也合适）；
  // 低阈值要高于背景噪声（所有像素的 80 分位 + 8），否则纸张纹理会把整片连成一块
  thresholdRows(roi, y0, y1) {
    const buf = this.roi, W = roi.W;
    const hist = new Uint32Array(256);
    y0 = Math.max(0, Math.floor(y0)); y1 = Math.min(roi.H, Math.ceil(y1));
    for (let i = y0 * W, e = y1 * W; i < e; i++) hist[buf[i]]++;
    const all = (y1 - y0) * W;
    let acc = 0, noise = 0;
    for (let i = 0; i < 256; i++) { acc += hist[i]; if (acc >= all * 0.8) { noise = i; break; } }
    const lowMin = Math.max(18, noise + 8);
    let tot = 0;
    for (let i = lowMin; i < 256; i++) tot += hist[i];
    let p90 = -1;
    if (tot >= 20) {
      let a2 = 0; p90 = 255;
      for (let i = 255; i >= lowMin; i--) { a2 += hist[i]; if (a2 >= tot * 0.1) { p90 = i; break; } }
    }
    return thresholdsFrom(this.thr, lowMin, p90);
  }

  // 答案区：低阈值连通、高阈值确认（滞后阈值）
  labelAnswer(roi, y0, y1) {
    const { lo, hi } = this.thresholdRows(roi, y0, y1);
    return this.labelRuns(this.roi, roi.W, roi.H, lo, Math.ceil(0.35 * HN), 2.5 * HN, 6 * HN, hi);
  }

  // 行程编码连通域（8 连通）。bottomRows 行内超过 bottomMax 的长行程视为横线残留丢掉
  labelRuns(buf, W, Hh, T, bottomRows = 0, bottomMax = 1e9, anyMax = 1e9, Thigh = 0, rowFrom = 0, rowTo = Hh) {
    const { rx0, rx1, ry, rpar, rmax } = this;
    const cap = rx0.length;
    let n = 0, prevS = 0, prevE = 0;
    const find = (i) => { while (rpar[i] !== i) { rpar[i] = rpar[rpar[i]]; i = rpar[i]; } return i; };
    // 背景快速跳过：4 个像素一组，全都小于 pw（≤ T 的最大 2 的幂）就整组跳过；结果和逐像素扫完全一样
    const u32 = buf === this.roi ? this.roi32 : null;
    let pw = 1; while (pw * 2 <= T) pw *= 2;
    const M = (((256 - pw) & 0xff) * 0x01010101) >>> 0;
    for (let r = rowFrom; r < rowTo; r++) {
      const curS = n, row = r * W;
      const lim = r >= Hh - bottomRows ? bottomMax : anyMax;
      const wEnd = (row + W) >> 2;
      let q = prevS;
      let c = 0;
      while (c < W) {
        if (buf[row + c] < T) {
          c++;
          if (u32 !== null && ((row + c) & 3) === 0) {
            let i = (row + c) >> 2;
            while (i < wEnd && (u32[i] & M) === 0) i++;
            c = (i << 2) - row;
          }
          continue;
        }
        const s = c;
        let mx = 0;
        while (c < W && buf[row + c] >= T) { if (buf[row + c] > mx) mx = buf[row + c]; c++; }
        if (c - s > lim || n >= cap) continue;
        rx0[n] = s; rx1[n] = c; ry[n] = r; rpar[n] = n; rmax[n] = mx;
        while (q < prevE && rx1[q] < s) q++;
        for (let p = q; p < prevE && rx0[p] <= c; p++) {
          const ra = find(n), rb = find(p);
          if (ra !== rb) { if (ra < rb) rpar[rb] = ra; else rpar[ra] = rb; }
        }
        n++;
      }
      prevS = curS; prevE = n;
    }
    // 整理成连通域
    const comps = [];
    const id = this.rcomp;
    const map = new Int32Array(n).fill(-1);
    for (let i = 0; i < n; i++) {
      const r = find(i);
      let ci = map[r];
      if (ci < 0) { ci = map[r] = comps.length; comps.push({ id: ci, x0: 1e9, x1: -1, y0: 1e9, y1: -1, area: 0, rs: 0, rn: 0, mx: 0, cy0: -Infinity, cy1: Infinity }); }
      id[i] = ci;
      const C = comps[ci];
      if (rx0[i] < C.x0) C.x0 = rx0[i];
      if (rx1[i] > C.x1) C.x1 = rx1[i];
      if (ry[i] < C.y0) C.y0 = ry[i];
      if (ry[i] + 1 > C.y1) C.y1 = ry[i] + 1;
      C.area += rx1[i] - rx0[i];
      if (rmax[i] > C.mx) C.mx = rmax[i];
      C.rn++;
    }
    // 行程按连通域分组（计数排序）
    let off = 0;
    for (const C of comps) { C.rs = off; off += C.rn; C.rn = 0; }
    const ord = this.rorder;
    for (let i = 0; i < n; i++) { const C = comps[id[i]]; ord[C.rs + C.rn++] = i; }
    // 去掉噪点
    const kept = comps.filter(C => C.mx >= Thigh && !(C.area < 4 || (C.x1 - C.x0 < 0.1 * HN && C.y1 - C.y0 < 0.1 * HN && C.area < 0.006 * HN * HN)));
    return { comps: kept, nRuns: n };
  }

  // B 题：横线上方从下往上依次是 [手写答案] [谷] [印刷题目]。用像素级行投影找谷，按连通域中心分上下。
  splitQuestionAnswer(roi, comps) {
    if (!comps.length) return null;
    const Hr = roi.H;
    const P = new Float32Array(Hr);
    for (const c of comps) this.forRuns(piece(c, -1e9, 1e9, 0, 0, 0, undefined), (x0, x1, y) => { P[y] += x1 - x0; });
    const S = new Float32Array(Hr);
    for (let y = 0; y < Hr; y++) S[y] = (P[y] + (y > 0 ? P[y - 1] : 0) + (y + 1 < Hr ? P[y + 1] : 0)) / 3;
    const thr = 0.5;
    let yb = Hr - 1;                       // 最低的墨迹行（离横线最近）
    while (yb >= 0 && S[yb] < thr) yb--;
    if (yb < 0) return null;
    const db = Hr - 1 - yb;                // 离横线的距离
    const findTop = (from) => {            // 从 from 往上走到连续空白 ≥0.4HN 的地方
      let y = from, gap = 0, top = from;
      while (y >= 0 && from - y < 2.2 * HN) {
        if (S[y] >= thr) { top = y; gap = 0; } else if (++gap > 0.4 * HN) break;
        y--;
      }
      return top;
    };
    if (db > 1.0 * HN) {
      // 横线上面一段空白才有字 → 没写答案，最低的那行就是题目
      return { answer: false, valley: yb + 1, qTop: findTop(yb) };
    }
    // 先找印刷行的基线：印刷字的底边对齐，在底边直方图上形成尖峰（手写字底参差不齐）
    {
      const hist = new Float32Array(Hr + 2);
      let nC = 0;
      for (const c of comps) {
        const hh = c.y1 - c.y0;
        if (hh < 0.4 * HN || hh > 1.5 * HN || c.y1 > yb - 0.45 * HN) continue;
        hist[c.y1] += 1; nC++;
      }
      let by = -1, bc = 0;
      for (let y = 1; y <= Hr; y++) {
        const v = hist[y - 1] * 0.5 + hist[y] + hist[y + 1] * 0.5;
        if (v > bc) { bc = v; by = y; }
      }
      if (by > 0 && bc >= 2.5 && bc >= 0.3 * nC) {
        // 基线以下 1 像素起算答案；基线以上一个字高是题目
        const V = Math.min(Hr - 1, by + 1);
        if (yb - V >= 0.3 * HN) return { answer: true, valley: V, qTop: Math.max(0, Math.round(by - 1.6 * HN)) };
      }
    }
    // 退路：在答案底部上方 0.6~2.3 HN 范围找最空的一行
    let best = -1, bv = 1e9;
    const target = yb - 1.3 * HN;
    for (let y = Math.round(yb - 0.6 * HN); y >= Math.max(0, Math.round(yb - 2.3 * HN)); y--) {
      const v = S[y] + 0.02 * Math.abs(y - target);
      if (v < bv) { bv = v; best = y; }
    }
    if (best < 0) return null;
    // 谷上方要有题目
    let yq = best;
    while (yq >= 0 && S[yq] < thr) yq--;
    if (yq < 0 || best - yq > 1.2 * HN) return { answer: false, valley: yb + 1, qTop: findTop(yb) };
    return { answer: true, valley: best, qTop: findTop(yq) };
  }

  // 连通域按行裁剪成一个“虚拟连通域”（共用行程）
  clipComp(c, a, b, id) {
    const v = { ...c, id, cy0: Math.max(c.cy0, a), cy1: Math.min(c.cy1, b), x0: 1e9, x1: -1, y0: 1e9, y1: -1, area: 0 };
    this.forRuns(piece(v, -1e9, 1e9, 0, 0, 0, undefined), (x0, x1, y) => {
      if (x0 < v.x0) v.x0 = x0; if (x1 > v.x1) v.x1 = x1; if (y < v.y0) v.y0 = y; if (y + 1 > v.y1) v.y1 = y + 1; v.area += x1 - x0;
    });
    return v.area >= 3 ? v : null;
  }

  // 按竖直投影分行带
  bands(roi, comps, maxGap) {
    if (!comps.length) return [];
    const prof = new Float32Array(roi.H);
    for (const c of comps) for (let y = c.y0; y < c.y1; y++) prof[y] += 1;
    const out = [];
    let y = 0;
    while (y < roi.H) {
      if (!prof[y]) { y++; continue; }
      const s = y;
      let e = y, gap = 0;
      while (y < roi.H) {
        if (prof[y]) { e = y; gap = 0; } else if (++gap > maxGap) break;
        y++;
      }
      out.push({ y0: s, y1: e + 1 });
    }
    return out;
  }

  // 离横线最近（最下面）的一条行带里的连通域
  lowestBand(roi, comps, maxGap, needNearLine = false) {
    const bs = this.bands(roi, comps, maxGap);
    if (!bs.length) return [];
    const b = bs[bs.length - 1];
    if (needNearLine && roi.H - b.y1 > 1.0 * HN) return [];
    return comps.filter(c => (c.y0 + c.y1) / 2 >= b.y0 && (c.y0 + c.y1) / 2 <= b.y1);
  }

  // ---------------- 切分 + 识别 ----------------
  buildPrims(roi, comps, mode) {
    if (!comps.length) return { prims: objArray(), Hb: HN };
    const cs = comps.slice().sort((p, q) => p.x0 - q.x0);
    // 水平重叠过半的合成一个“基元”（二、三、六的点、断笔……）
    const par = cs.map((_, i) => i);
    const f = i => { while (par[i] !== i) i = par[i] = par[par[i]]; return i; };
    for (let i = 0; i < cs.length; i++) for (let j = i + 1; j < cs.length; j++) {
      if (cs[j].x0 >= cs[i].x1) break;
      const ov = Math.min(cs[i].x1, cs[j].x1) - cs[j].x0;
      const mw = Math.min(cs[i].x1 - cs[i].x0, cs[j].x1 - cs[j].x0);
      if (ov > (isPrint(mode) ? 0.5 : 0.8) * mw) { const a = f(i), b = f(j); if (a !== b) par[b] = a; }
    }
    const groups = new Map();
    cs.forEach((c, i) => { const r = f(i); if (!groups.has(r)) groups.set(r, []); groups.get(r).push(c); });
    let prims = [...groups.values()].map(g => ({
      pieces: g.map(c => piece(c, -1e9, 1e9, 0, 0, 0, undefined)),
      x0: Math.min(...g.map(c => c.x0)), x1: Math.max(...g.map(c => c.x1)),
      y0: Math.min(...g.map(c => c.y0)), y1: Math.max(...g.map(c => c.y1)), split: false,
    })).sort((p, q) => p.x0 - q.x0);
    const hs = prims.map(p => p.y1 - p.y0).sort((a, b) => a - b);
    let Hb = hs[Math.min(hs.length - 1, Math.floor(hs.length * 0.8))];
    if (mode !== 'dig') Hb = Math.max(Hb, 0.6 * HN);
    let hd = 0;
    if (mode === 'pd') {
      prims = this.pitchSplit(prims, Hb);
      const dl = prims.filter(p => { const w = p.x1 - p.x0, h = p.y1 - p.y0; return h >= 0.45 * Hb && w >= 0.4 * h && w <= 0.85 * h; })
        .map(p => p.y1 - p.y0).sort((a, b) => a - b);
      hd = dl.length >= 2 ? dl[dl.length >> 1] : 0;
    }
    // 太宽的基元（粘连/连笔）：在列投影所有足够深的谷处切开，之后由 DP 决定要不要再合回去
    const maxW = this.split[mode].maxW * Hb, forceW = this.split[mode].forceW * Hb;
    const out = [];
    for (const p of prims) {
      const wdt = p.x1 - p.x0;
      if (wdt <= maxW || wdt < 8) { out.push(p); continue; }
      // 手写：分界线可以是斜的（相邻字横向重叠时竖切总会切掉一块）。
      // 把基元画成小位图，对每个位置 c 试几种斜率，取穿过墨迹最少的那条线
      const hgt = p.y1 - p.y0, ym = (p.y0 + p.y1) / 2;
      const bmp = new Uint8Array(wdt * hgt);
      for (const pc of p.pieces) this.forRuns(pc, (x0, x1, y) => bmp.fill(1, (y - p.y0) * wdt + x0 - p.x0, (y - p.y0) * wdt + x1 - p.x0));
      const slopes = isPrint(mode) ? [0] : [0, -0.2, 0.2, -0.4, 0.4];
      const cost = new Float32Array(wdt).fill(1e9), cslope = new Float32Array(wdt);
      for (let c = 1; c < wdt - 1; c++) {
        for (const sl of slopes) {
          let n = 0, ok = true;
          for (let y = 0; y < hgt; y++) {
            const x = Math.round(c + sl * (y + p.y0 - ym));
            if (x < 1 || x >= wdt - 1) { ok = false; break; }
            n += bmp[y * wdt + x];
          }
          if (!ok) continue;
          const v = n + 0.3 * Math.abs(sl) * 2;          // 同样干净时偏好竖切
          if (v < cost[c]) { cost[c] = v; cslope[c] = sl; }
        }
      }
      const valid = Array.from(cost).filter(v => v < 1e8).sort((a, b) => a - b);
      if (!valid.length) { out.push(p); continue; }
      const deep = Math.max(2, 0.3 * valid[Math.floor(valid.length * 0.6)]);
      const minPiece = Math.max(3, 0.22 * Hb);
      const cuts = [];
      for (let x = Math.ceil(minPiece); x < wdt - minPiece; x++) {
        if (cost[x] > deep || cost[x] > cost[x - 1] || cost[x] > cost[x + 1]) continue;
        const last = cuts[cuts.length - 1];
        if (last !== undefined && x - last < minPiece) { if (cost[x] < cost[last]) cuts[cuts.length - 1] = x; continue; }
        cuts.push(x);
      }
      if (!cuts.length && wdt > forceW) {
        // 没有干净的分界：在中间区域最省墨的位置切一刀
        let bx = -1, bv = 1e9;
        for (let x = Math.floor(wdt * 0.3); x < Math.ceil(wdt * 0.7); x++) {
          const v = cost[x] + 0.01 * Math.abs(x - wdt / 2);
          if (v < bv) { bv = v; bx = x; }
        }
        if (bx > 0) cuts.push(bx);
      }
      // 相邻两条斜线在整个高度上不能交叉
      for (let t = cuts.length - 1; t > 0; t--) {
        if (cuts[t] - cuts[t - 1] - Math.abs(cslope[cuts[t]] - cslope[cuts[t - 1]]) * hgt / 2 < 2) cuts.splice(cost[cuts[t]] < cost[cuts[t - 1]] ? t - 1 : t, 1);
      }
      const bnd = [{ c: -1e9, s: 0 }, ...cuts.map(c => ({ c: p.x0 + c, s: cslope[c] })), { c: 1e9, s: 0 }];
      const pieces = [];
      for (let t = 0; t + 1 < bnd.length; t++) {
        const L = bnd[t], R = bnd[t + 1];
        const Q = { pieces: [], x0: 1e9, x1: -1, y0: 1e9, y1: -1, split: true };
        for (const pc of p.pieces) {
          // 只有整块都在原来范围内的连通域才需要裁；把父块的边界和新斜线组合起来
          Q.pieces.push(piece(pc.c, L.c > -1e8 ? L.c : pc.cx0, R.c < 1e8 ? R.c : pc.cx1,
            L.c > -1e8 ? L.s : (pc.s0 || 0), R.c < 1e8 ? R.s : (pc.s1 || 0), ym, undefined));
        }
        let has = false;
        for (const pc of Q.pieces) this.forRuns(pc, (x0, x1, y) => {
          has = true; if (x0 < Q.x0) Q.x0 = x0; if (x1 > Q.x1) Q.x1 = x1; if (y < Q.y0) Q.y0 = y; if (y + 1 > Q.y1) Q.y1 = y + 1;
        });
        Q.pieces = Q.pieces.filter(pc => { let any = false; this.forRuns(pc, () => { any = true; }); return any; });
        if (has) pieces.push(Q);
      }
      if (pieces.length > 1) out.push(...pieces); else out.push(p);
    }
    return { prims: out.sort((p, q) => p.x0 - q.x0), Hb, hd };
  }

  // 印刷数字等宽：比单个数字宽很多、高度又像数字的基元，按数字宽度等分，切点在附近最细处
  pitchSplit(prims, Hb) {
    // 单个数字：宽高比 0.4~0.85、不太矮；印刷数字比汉字矮，所以不能拿整行的字高当基准
    const digitLike = prims.filter(p => { const w = p.x1 - p.x0, h = p.y1 - p.y0; return h >= 0.45 * Hb && w >= 0.4 * h && w <= 0.85 * h; });
    const med = a => a.sort((x, y) => x - y)[a.length >> 1];
    let wd, hd;
    if (digitLike.length >= 2) {
      wd = med(digitLike.map(p => p.x1 - p.x0)); hd = med(digitLike.map(p => p.y1 - p.y0));
    } else {
      // 单个数字太少（都粘在一起）：数字比汉字矮，取较矮基元的高度，宽度按等宽数字的宽高比 0.58 估计
      const hs = prims.map(p => p.y1 - p.y0).filter(v => v >= 0.5 * Hb && v <= 0.95 * Hb);
      if (!hs.length) return prims;
      hd = med(hs); wd = 0.58 * hd;
    }
    const out = [];
    for (const p of prims) {
      const w = p.x1 - p.x0, h = p.y1 - p.y0;
      const n = Math.round(w / (wd * 1.08));
      if (n < 2 || w < 1.35 * wd || h > 1.12 * hd || h < 0.8 * hd) { out.push(p); continue; }
      const prof = new Float32Array(w);
      for (const pc of p.pieces) this.forRuns(pc, (x0, x1) => { for (let x = x0; x < x1; x++) prof[x - p.x0]++; });
      const bounds = [p.x0];
      for (let t = 1; t < n; t++) {
        const e = Math.round(t * w / n), r = Math.max(1, Math.round(0.18 * w / n));
        let bx = e, bv = 1e9;
        for (let x = e - r; x <= e + r; x++) if (x > 0 && x < w && prof[x] + 0.05 * Math.abs(x - e) < bv) { bv = prof[x] + 0.05 * Math.abs(x - e); bx = x; }
        bounds.push(p.x0 + bx);
      }
      bounds.push(p.x1);
      for (let t = 0; t + 1 < bounds.length; t++) {
        const a = bounds[t], b = bounds[t + 1];
        const Q = { pieces: [], x0: a, x1: b, y0: 1e9, y1: -1, split: true };
        for (const pc of p.pieces) if (pc.c.x1 > a && pc.c.x0 < b) Q.pieces.push(piece(pc.c, Math.max(pc.cx0, a), Math.min(pc.cx1, b), 0, 0, 0, undefined));
        for (const pc of Q.pieces) this.forRuns(pc, (x0, x1, y) => { if (y < Q.y0) Q.y0 = y; if (y + 1 > Q.y1) Q.y1 = y + 1; });
        if (Q.y1 > 0) out.push(Q);
      }
    }
    return out;
  }

  forRuns(pc, fn) {
    const { rx0, rx1, ry, rorder } = this;
    const C = pc.c, cy0 = C.cy0, cy1 = C.cy1;
    const s0 = pc.s0 || 0, s1 = pc.s1 || 0, yr = pc.yr || 0;
    for (let k = C.rs, e = C.rs + C.rn; k < e; k++) {
      const i = rorder[k];
      const y = ry[i];
      if (y < cy0 || y >= cy1) continue;
      const lo = s0 ? Math.round(pc.cx0 + s0 * (y - yr)) : pc.cx0;
      const hi = s1 ? Math.round(pc.cx1 + s1 * (y - yr)) : pc.cx1;
      const x0 = Math.max(rx0[i], lo), x1 = Math.min(rx1[i], hi);
      if (x1 > x0) fn(x0, x1, y);
    }
  }

  // 候选 = 连续 1~4 个基元。返回每个候选的 log 概率（已按模式屏蔽类别）
  candidates(prims, Hb, mode, hd = 0) {
    const n = prims.length;
    const cands = [];
    const maxCW = (mode === 'dig' ? 1.2 : mode === 'han' ? this.hanMaxCW : mode === 'pd' ? 1.5 : 1.7) * Hb;
    const maxP = isPrint(mode) ? 2 : mode === 'dig' ? 3 : this.hanMaxP;      // 一个字最多由几个基元组成
    // 先认所有单块，记下哪些块“单独就很有把握是一个完整的字”
    const allow = MASK[mode];
    const single = new Array(n), conf = new Uint8Array(n);
    for (let i = 0; i < n; i++) {
      const lp = this.classify(mergePieces(prims, i, i), mode);
      single[i] = lp;
      let lse = -1e9, bk = -1;
      for (let k = 0; k < 27; k++) if (allow(k)) { lse = logAdd(lse, lp[k]); if (bk < 0 || lp[k] > lp[bk]) bk = k; }
      const pBest = Math.exp(lp[bk] - lse), pOther = Math.exp(lp[OTHER]);
      const rw = (prims[i].x1 - prims[i].x0) / Hb;
      conf[i] = bk !== OTHER && pBest >= this.confP && (isPrint(mode) || pOther <= 0.15) && widthPenalty(bk, rw, mode) > -0.3 ? 1 : 0;
    }
    for (let i = 0; i < n; i++) {
      let x1 = -1e9, y0 = 1e9, y1 = -1e9, gap = 0, small = 0;
      for (let j = i; j < Math.min(n, i + maxP); j++) {
        const p = prims[j];
        if (j > i) gap = Math.max(gap, p.x0 - x1);
        x1 = Math.max(x1, p.x1); y0 = Math.min(y0, p.y0); y1 = Math.max(y1, p.y1);
        if (isSmall(p, Hb)) small++;
        const x0 = prims[i].x0;
        if (j > i && x1 - x0 > maxCW) break;
        if (j > i && gap > 0.6 * Hb) break;
        if (j > i && isPrint(mode) && small && small < j - i + 1) break;
        // 延迟合并：区间里每一块单独都已被很有把握地认成完整的字，就不再合并
        if (j > i && this.lazyMerge) {
          let allConf = true;
          for (let t = i; t <= j && allConf; t++) if (!conf[t]) allConf = false;
          if (allConf) continue;
        }
        const c = { i, j, x0, x1, y0, y1, w: x1 - x0, h: y1 - y0, gap };
        c.logp = j === i ? single[i] : this.classify(mergePieces(prims, i, j), mode);
        c.rw = c.w / Hb;
        c.geo = j > i ? -6 * Math.max(0, gap / Hb - 0.3) : 0;
        if (mode === 'dig' && j > i && gap > 0.08 * Hb) {
          let tall = 0;
          for (let t = i; t <= j; t++) if (prims[t].y1 - prims[t].y0 >= 0.45 * Hb) tall++;
          if (tall >= 2) c.geo -= 5;                 // “00”之类分开写的两个数字不能当成一个
        }
        c.wpen = new Float32Array(27);
        for (let k = 0; k < 27; k++) c.wpen[k] = widthPenalty(k, c.rw, mode);
        if (hd && c.h < 1.06 * hd && c.w > 0.3 * hd) c.wpen[OTHER] -= 8;   // 和数字一样矮 → 不是汉字/括号
        c.small = c.h < 0.4 * Hb && c.w < 0.5 * Hb;
        if (mode === 'dig') {                     // 手写数字：写得小的 0 很常见，小块也可以是数字，只轻微扣分
          const rh = c.h / Hb;
          if (rh < 0.5) for (let k = 0; k < N_DIG; k++) c.wpen[k] -= 4 * (0.5 - rh);
        }
        c.skip = j === i ? -(2 + 7 * Math.min(1, c.h / Hb) * Math.min(1, c.w / (0.5 * Hb))) : NEG;
        cands.push(c);
      }
    }
    return cands;
  }

  // 把若干块（piece）的行程按 forRuns 同样的规则裁好，依次写进 this.seg：[x0, x1, y, x0, x1, y, ...]，返回写了几个数
  gatherRuns(pieces) {
    const { rx0, rx1, ry, rorder } = this;
    let seg = this.seg, n = 0;
    for (let p = 0; p < pieces.length; p++) {
      const pc = pieces[p];
      const C = pc.c, cy0 = C.cy0, cy1 = C.cy1;
      const s0 = pc.s0 || 0, s1 = pc.s1 || 0, yr = pc.yr || 0;
      if (n + 3 * C.rn > seg.length) { const t = new Int32Array(Math.max(seg.length * 2, n + 3 * C.rn)); t.set(seg.subarray(0, n)); seg = this.seg = t; }
      for (let k = C.rs, e = C.rs + C.rn; k < e; k++) {
        const i = rorder[k];
        const y = ry[i];
        if (y < cy0 || y >= cy1) continue;
        const lo = s0 ? Math.round(pc.cx0 + s0 * (y - yr)) : pc.cx0;
        const hi = s1 ? Math.round(pc.cx1 + s1 * (y - yr)) : pc.cx1;
        const x0 = Math.max(rx0[i], lo), x1 = Math.min(rx1[i], hi);
        if (x1 > x0) { seg[n] = x0; seg[n + 1] = x1; seg[n + 2] = y; n += 3; }
      }
    }
    return n;
  }

  classify(pieces, mode) {
    // 1) 外接框（行程先收集到复用的整数数组里：不用回调、不分配内存，比遍历两遍 forRuns 快）
    const n3 = this.gatherRuns(pieces), seg = this.seg;
    let bx0 = 1e9, bx1 = -1, by0 = 1e9, by1 = -1;
    for (let k = 0; k < n3; k += 3) {
      const x0 = seg[k], x1 = seg[k + 1], y = seg[k + 2];
      if (x0 < bx0) bx0 = x0; if (x1 > bx1) bx1 = x1; if (y < by0) by0 = y; if (y + 1 > by1) by1 = y + 1;
    }
    const bw = bx1 - bx0, bh = by1 - by0;
    const logp = new Float32Array(27);
    if (bw <= 0 || bh <= 0 || bw > 256 || bh > 256) { logp.fill(-20); return logp; }
    // 2) 填二值小图
    const clf = isPrint(mode) ? this.clfPrint : this.clfHand;
    const crop = clf.crop;
    crop.fill(0, 0, bw * bh);
    for (let k = 0; k < n3; k += 3) { const r = (seg[k + 2] - by0) * bw - bx0; crop.fill(1, r + seg[k], r + seg[k + 1]); }
    // 3) 与训练完全一致的归一化（在 WASM 里做）：等比缩进 20 框，48x48 子采样双线性，再 2x2 平均成 24x24
    const out = clf.runCrop(bw, bh);
    if (this.debugCrops) this.debugCrops.push({ inp: Array.from(clf.input), out: Array.from(out).slice(0, 27), bw, bh });
    this.lastCalls++;
    let m = -1e9;
    for (let c = 0; c < 27; c++) if (out[c] > m) m = out[c];
    let s = 0;
    for (let c = 0; c < 27; c++) s += Math.exp(out[c] - m);
    const ls = m + Math.log(s);
    for (let c = 0; c < 27; c++) logp[c] = out[c] - ls;
    return logp;
  }

  // 自由解码：每个候选取模式内最可能的类别，DP 找总分最高的切分
  decode(roi, comps, mode) {
    const { prims, Hb, hd } = this.buildPrims(roi, comps, mode);
    const cands = this.candidates(prims, Hb, mode, hd);
    return this.freeDecode(prims, cands, Hb, mode);
  }

  freeDecode(prims, cands, Hb, mode) {
    const n = prims.length;
    const allow = MASK[mode];
    const best = new Float64Array(n + 1).fill(NEG); best[0] = 0;
    const back = new Array(n + 1);
    for (const c of cands) {
      // 在模式允许的类别里重新归一化
      let lse = -1e9;
      for (let k = 0; k < 27; k++) if (allow(k)) lse = logAdd(lse, c.logp[k]);
      c.lse = lse;
      // 网络认为“这不是一个完整的字”的概率（合并/碎块），只看“其它”类
      c.garb = allow(OTHER) ? 0 : this.garbW * Math.log(Math.max(1e-4, 1 - Math.exp(c.logp[OTHER])));
      let bk = -1, bv = -1e9;
      for (let k = 0; k < 27; k++) if (allow(k) && c.logp[k] + c.wpen[k] > bv) { bv = c.logp[k] + c.wpen[k]; bk = k; }
      c.best = bk; c.bestLp = c.logp[bk] - lse; c.bestScore = bv - lse;
      if (!isPrint(mode) && c.skip > NEG / 2 && c.h >= 0.4 * Hb) {
        const conf = Math.exp(c.bestLp) * (1 - Math.exp(c.logp[OTHER]));   // 像一个完整的数字/汉字的程度
        c.skip -= 8 * conf;
      }
    }
    const byStart = groupBy(cands, n);
    for (let b = 0; b < n; b++) {
      if (best[b] <= NEG / 2) continue;
      for (const c of byStart[b]) {
        let s, sym;
        if (c.small && isPrint(mode)) { s = -0.3; sym = null; }      // 印刷行里的逗号、点：跳过
        else { s = c.bestScore + c.geo + c.garb; sym = c.best; }
        let v = best[b] + s;
        if (v > best[c.j + 1]) { best[c.j + 1] = v; back[c.j + 1] = { c, sym, s }; }
        v = best[b] + c.skip;                                            // 杂点：跳过
        if (v > best[c.j + 1]) { best[c.j + 1] = v; back[c.j + 1] = { c, sym: null, s: c.skip, junk: true }; }
      }
    }
    const chars = [];
    let b = n;
    while (b > 0 && back[b]) {
      const { c, sym } = back[b];
      if (sym !== null) chars.push({ ch: clsChar(sym), cls: sym, p: Math.exp(c.bestLp), x0: c.x0, x1: c.x1, y0: c.y0, y1: c.y1 });
      else if (!back[b].junk) chars.push({ ch: ',', cls: -1, p: 1, x0: c.x0, x1: c.x1, y0: c.y0, y1: c.y1 });
      b = c.i;
    }
    chars.reverse();
    return { chars, score: n ? best[n] : 0, prims, cands, Hb, byStart };
  }

  // 学生答案：自由解码 + 和每个可接受写法做强制对齐，比较得分
  // 学生答案：先自由解码（这一步要用连通域，必须在重新标注前做完）
  answerDecode(roi, comps, mode) {
    comps = comps.filter(c => !(c.y0 > roi.H - 0.3 * HN && c.y1 - c.y0 <= Math.max(3, 0.12 * HN)));
    // 涂改：几乎实心的一大团（正常字在这个尺度下填充率 0.4~0.75），当作没写
    comps = comps.filter(c => { const w = c.x1 - c.x0, h = c.y1 - c.y0; return !(w >= 0.6 * HN && h >= 0.6 * HN && c.area > 0.82 * w * h); });
    if (!comps.length) return null;
    return this.decode(roi, comps, mode);
  }

  // 再和每个可接受写法做强制对齐，用对齐特征判对错
  decide(dec, accepted, mode) {
    if (!dec || !dec.prims.length) return { text: '', correct: false, blank: true, chars: [], margin: Infinity };
    const text = dec.chars.filter(c => c.cls >= 0).map(c => c.ch).join('');
    let bestExp = NEG, bestPath = null;
    for (const s of accepted) {
      const r = this.align(dec, s, mode);
      if (r.score > bestExp) { bestExp = r.score; bestPath = r; }
    }
    const margin = dec.score - bestExp;
    const m = bestPath ? [...bestPath.text].length : 1;
    const feats = {
      margin: Math.min(margin, 60), marginPerChar: Math.min(margin, 60) / m, minLp: bestPath ? Math.max(-12, bestPath.minLp) : -12,
      nLow: bestPath ? bestPath.chars.filter(c => c.p < 0.1).length : m, lenDiff: Math.abs([...text].length - m),
      exact: accepted.includes(text) ? 1 : 0, m,
    };
    // 自由识别每个字都很有把握、但位数和标准答案不同（多写/少写一位、一个零）→ 判错
    const freeChars = dec.chars.filter(c => c.cls >= 0);
    const freeMinP = freeChars.length ? Math.min(...freeChars.map(c => c.p)) : 0;
    let correct;
    if (feats.exact) correct = true;
    else if (!bestPath || bestExp <= NEG / 2) correct = false;
    else if (feats.lenDiff >= 1 && freeMinP >= this.lenRuleP) correct = false;
    else correct = this.scoreFeats(feats) > 0;
    const lowConf = !feats.exact && correct;   // 识别结果和答案不完全一致但对齐分数够 → 判对但提醒复核
    const chars = correct && bestPath ? bestPath.chars : dec.chars;
    return { text: correct && bestPath ? bestPath.text : text, rawText: text, correct, blank: false, chars, margin, lowConf, nPrims: dec.prims.length, feats };
  }

  // 判对打分：>0 判对。权重由 test/fit_decision.py 在合成测试集上拟合
  scoreFeats(f) {
    const W = this.decisionW || DECISION_W;
    return W.b + W.margin * f.margin + W.marginPerChar * f.marginPerChar + W.minLp * f.minLp + W.nLow * f.nLow + W.lenDiff * f.lenDiff;
  }

  align(dec, target, mode) {
    const { prims, byStart } = dec;
    const n = prims.length, m = target.length;
    const tc = [...target].map(charCls);
    const dp = new Float64Array((m + 1) * (n + 1)).fill(NEG);
    const bk = new Array((m + 1) * (n + 1));
    dp[0] = 0;
    for (let b = 0; b < n; b++) for (let k = 0; k <= m; k++) {
      const cur = dp[k * (n + 1) + b];
      if (cur <= NEG / 2) continue;
      for (const c of byStart[b]) {
        const e = c.j + 1;
        {
          const v = cur + (c.small && isPrint(mode) ? Math.max(-0.3, c.skip) : c.skip), idx = k * (n + 1) + e;
          if (v > dp[idx]) { dp[idx] = v; bk[idx] = { k, b, c, sym: null }; }
        }
        if (k < m) {
          const lp = c.logp[tc[k]] - c.lse;
          const v = cur + lp + c.wpen[tc[k]] + c.geo + c.garb - (c.small && isPrint(mode) ? 6 : 0);
          const idx = (k + 1) * (n + 1) + e;
          if (v > dp[idx]) { dp[idx] = v; bk[idx] = { k, b, c, sym: tc[k], lp }; }
        }
      }
    }
    const score = dp[m * (n + 1) + n];
    if (score <= NEG / 2) return { score: NEG, minLp: -Infinity, chars: [], text: '' };
    const chars = [];
    let minLp = 0;
    let k = m, b = n;
    while (b > 0) {
      const s = bk[k * (n + 1) + b];
      if (s.sym !== null) { chars.push({ ch: clsChar(s.sym), cls: s.sym, p: Math.exp(s.lp), x0: s.c.x0, x1: s.c.x1, y0: s.c.y0, y1: s.c.y1 }); minLp = Math.min(minLp, s.lp); }
      k = s.k; b = s.b;
    }
    chars.reverse();
    return { score, minLp, chars, text: target };
  }
}

// ---------------- 工具函数 ----------------
const isSmall = (p, Hb) => (p.y1 - p.y0) < 0.4 * Hb && (p.x1 - p.x0) < 0.5 * Hb;

function logAdd(a, b) { const m = a > b ? a : b; return m + Math.log(Math.exp(a - m) + Math.exp(b - m)); }

function groupBy(cands, n) {
  const g = Array.from({ length: n }, () => []);
  for (const c of cands) g[c.i].push(c);
  return g;
}

// 灰度图缩放 + 旋转（最近邻，空白处填纸色），只给预热造变体用
export function transformGray(src, scale, deg) {
  const W = Math.round(src.w * scale), H = Math.round(src.h * scale);
  const out = new Uint8Array(W * H).fill(235);
  const c = Math.cos(deg * Math.PI / 180), sn = Math.sin(deg * Math.PI / 180);
  const cx = W / 2, cy = H / 2, sx0 = src.w / 2, sy0 = src.h / 2, inv = 1 / scale;
  for (let y = 0; y < H; y++) {
    const dy = y - cy;
    for (let x = 0; x < W; x++) {
      const dx = x - cx;
      const sx = Math.round((c * dx + sn * dy) * inv + sx0), sy = Math.round((-sn * dx + c * dy) * inv + sy0);
      if (sx >= 0 && sy >= 0 && sx < src.w && sy < src.h) out[y * W + x] = src.gray[sy * src.w + sx];
    }
  }
  return { gray: out, w: W, h: H };
}

// 空的“对象数组”：字面量 [] 在 V8 里是“小整数数组”，和平时装对象的数组结构不同，
// 传给已优化的 freeDecode 等函数会让它们作废重编（遇到未作答的题时）
function objArray() { const a = [null]; a.pop(); return a; }

// thresholdRows 的最后几步单独放一个小函数：阈值有时是整数有时是小数，放在大循环函数里时，
// V8 在循环中途编译（OSR）会一直按整数优化 lo + 6，一张新照片要反复作废重编几十次。
// 结果写进一个字段一开始就是小数的复用对象（调用方立刻解构，复用安全）
function thresholdsFrom(r, lowMin, p90) {
  const hi = p90 >= 0 ? Math.min(60, Math.max(22, p90 * 0.33)) : 40;
  const lo = Math.max(lowMin, 0.55 * hi);
  r.lo = lo; r.hi = Math.max(hi, lo + 6);
  return r;
}
// 先让 V8 看到小数和整数两种 lo：否则最早几次碰巧都是整数时，它会按整数加法优化 lo + 6，
// 之后每遇到小数阈值都 deopt 一次，而且那份优化代码不会作废（实测一张新照片里能反复 40 多次）。
// V8 要等函数被调用若干次后才开始记录类型反馈，所以要调够次数
{ const t = { lo: 0.5, hi: 0.5 }; for (let i = 0; i < 64; i++) thresholdsFrom(t, i & 1 ? 40 : 18, i & 2 ? 100 : -1); }

// “块”= 一个连通域被左右边界（可以是斜线）裁出的一部分。所有块都用这同一种形状创建：
// 形状不一样时，V8 遇到没见过的那种就会把已经优化好的函数作废重编（新照片的前几题会慢到 4ms）
function piece(c, cx0, cx1, s0, s1, yr, yr1) { return { c, cx0, cx1, s0, s1, yr, yr1 }; }

function mergePieces(prims, i, j) {
  const m = new Map();
  for (let t = i; t <= j; t++) for (const pc of prims[t].pieces) {
    const e = m.get(pc.c.id);
    if (e) { e.cx1 = pc.cx1; e.s1 = pc.s1 || 0; e.yr1 = pc.yr; }
    else m.set(pc.c.id, piece(pc.c, pc.cx0, pc.cx1, pc.s0 || 0, pc.s1 || 0, pc.yr || 0, pc.yr));
  }
  // 两条边界的参考行可能不同，统一换算到左边界的参考行
  for (const e of m.values()) if (e.s1 && e.yr1 !== undefined && e.yr1 !== e.yr) { e.cx1 += e.s1 * (e.yr - e.yr1); }
  return [...m.values()];
}

// A 题：从右往左，跳过“读作：”等至多 4 个非数字，再收集连续数字
function extractRightDigitRun(dec, W) {
  const cs = dec.chars;
  const Hb = dec.Hb;
  let i = cs.length - 1, skipped = 0;
  while (i >= 0 && !(cs[i].cls >= 0 && cs[i].cls < N_DIG)) {
    if (cs[i].cls >= 0) skipped++;
    if (skipped > 4) return null;
    i--;
  }
  if (i < 0 || skipped < 1) return null;      // 要有“读作”
  if (W - cs[i].x1 > 7 * Hb) return null;
  const to = i;
  let from = i, last = cs[i];
  let digits = cs[i].ch, minP = cs[i].p;
  for (i = i - 1; i >= 0; i--) {
    const c = cs[i];
    if (last.x0 - c.x1 > 1.1 * Hb) break;
    if (c.cls === -1) {                      // 小标点：题号后的点（右边留空）断开；紧贴数字的是切出来的碎屑，跳过
      if (last.x0 - c.x1 >= 0.12 * Hb) break;
      continue;
    }
    if (!(c.cls >= 0 && c.cls < N_DIG)) break;
    digits = c.ch + digits; minP = Math.min(minP, c.p); from = i; last = c;
  }
  digits = digits.replace(/^0+/, '');
  if (digits.length < 2 || digits.length > 12) return null;
  return { digits, from, to, minP };
}

// B 题：横线范围内的一串印刷汉字数字
function extractHanChain(dec, xa, xb) {
  const cs = dec.chars;
  const isHan = c => c.cls >= N_DIG && c.cls < N_DIG + N_HAN;
  let seed = -1;
  for (let i = 0; i < cs.length; i++) if (isHan(cs[i]) && cs[i].x1 > xa && cs[i].x0 < xb) { seed = i; break; }
  if (seed < 0) return null;
  const Hb = dec.Hb;
  let a = seed, b = seed;
  while (a - 1 >= 0 && isHan(cs[a - 1]) && cs[a].x0 - cs[a - 1].x1 < 1.1 * Hb) a--;
  while (b + 1 < cs.length && isHan(cs[b + 1]) && cs[b + 1].x0 - cs[b].x1 < 1.1 * Hb) b++;
  const chars = cs.slice(a, b + 1);
  if (chars.length < 2) return null;
  return { text: chars.map(c => c.ch).join(''), chars, minP: Math.min(...chars.map(c => c.p)) };
}

// 盒式缩小灰度图
export function downscale(gray, w, h, f) {
  const W = Math.max(1, Math.floor(w / f)), H = Math.max(1, Math.floor(h / f));
  const out = new Uint8Array(W * H);
  for (let y = 0; y < H; y++) {
    const sy0 = Math.floor(y * f), sy1 = Math.max(sy0 + 1, Math.floor((y + 1) * f));
    for (let x = 0; x < W; x++) {
      const sx0 = Math.floor(x * f), sx1 = Math.max(sx0 + 1, Math.floor((x + 1) * f));
      let s = 0;
      for (let yy = sy0; yy < sy1; yy++) for (let xx = sx0; xx < sx1; xx++) s += gray[yy * w + xx];
      out[y * W + x] = s / ((sy1 - sy0) * (sx1 - sx0));
    }
  }
  return { data: out, w: W, h: H };
}
