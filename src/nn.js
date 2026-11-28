// 字符分类网络：解析 chars.bin，优先用 WASM SIMD 推理，不支持时退回纯 JS（同样的算法）。
export const CLASSES = [...'0123456789零一二三四五六七八九十百千万亿两', '@'];
export const N_DIG = 10, N_HAN = 16, OTHER = 26;

function parseBin(buf) {
  const dv = new DataView(buf);
  const hl = dv.getUint32(0, true);
  const meta = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, hl)));
  const all = new Float32Array(buf.slice(4 + hl));
  const parts = [];
  let o = 0;
  for (const n of meta.sizes) { parts.push(all.subarray(o, o + n)); o += n; }
  return { meta, parts };
}

// 把 PyTorch 布局重排成推理用布局（输出通道在最内层）
function relayout(meta, parts) {
  const { c1, c2, h, nc } = meta;
  const ncp = (nc + 3) & ~3;
  const [w1, b1, w2, b2, w3, b3, w4, b4] = parts;
  const W1 = new Float32Array(25 * c1);            // [tap][c1]
  for (let c = 0; c < c1; c++) for (let t = 0; t < 25; t++) W1[t * c1 + c] = w1[c * 25 + t];
  const W2 = new Float32Array(9 * c1 * c2);        // [tap][ci][c2]
  for (let co = 0; co < c2; co++) for (let ci = 0; ci < c1; ci++) for (let t = 0; t < 9; t++)
    W2[(t * c1 + ci) * c2 + co] = w2[(co * c1 + ci) * 9 + t];
  const W3 = new Float32Array(36 * c2 * h);        // [(y*6+x)*c2+c][h]，torch 展平是 c*36+y*6+x
  for (let j = 0; j < h; j++) for (let c = 0; c < c2; c++) for (let p = 0; p < 36; p++)
    W3[(p * c2 + c) * h + j] = w3[j * c2 * 36 + c * 36 + p];
  const W4 = new Float32Array(h * ncp);            // [h][ncp]
  for (let k = 0; k < nc; k++) for (let j = 0; j < h; j++) W4[j * ncp + k] = w4[k * h + j];
  const B4 = new Float32Array(ncp); B4.set(b4);
  return { W1, B1: b1, W2, B2: b2, W3, B3: b3, W4, B4, c1, c2, h, nc, ncp };
}

function jsClassifier(L) {
  const { W1, B1, W2, B2, W3, B3, W4, B4, c1, c2, h, ncp } = L;
  const input = new Float32Array(576), out = new Float32Array(ncp);
  const A1 = new Float32Array(144 * c1), A2 = new Float32Array(36 * c2), A3 = new Float32Array(h);
  function run() {
    for (let oy = 0; oy < 12; oy++) for (let ox = 0; ox < 12; ox++) {
      const o = (oy * 12 + ox) * c1;
      for (let c = 0; c < c1; c++) A1[o + c] = B1[c];
      for (let ky = 0; ky < 5; ky++) {
        const iy = oy * 2 - 2 + ky; if (iy < 0 || iy >= 24) continue;
        for (let kx = 0; kx < 5; kx++) {
          const ix = ox * 2 - 2 + kx; if (ix < 0 || ix >= 24) continue;
          const v = input[iy * 24 + ix]; if (v === 0) continue;
          const w = (ky * 5 + kx) * c1;
          for (let c = 0; c < c1; c++) A1[o + c] += v * W1[w + c];
        }
      }
      for (let c = 0; c < c1; c++) if (A1[o + c] < 0) A1[o + c] = 0;
    }
    for (let oy = 0; oy < 6; oy++) for (let ox = 0; ox < 6; ox++) {
      const o = (oy * 6 + ox) * c2;
      for (let c = 0; c < c2; c++) A2[o + c] = B2[c];
      for (let ky = 0; ky < 3; ky++) {
        const iy = oy * 2 - 1 + ky; if (iy < 0 || iy >= 12) continue;
        for (let kx = 0; kx < 3; kx++) {
          const ix = ox * 2 - 1 + kx; if (ix < 0 || ix >= 12) continue;
          const a = (iy * 12 + ix) * c1;
          for (let ci = 0; ci < c1; ci++) {
            const v = A1[a + ci]; if (v === 0) continue;
            const w = ((ky * 3 + kx) * c1 + ci) * c2;
            for (let c = 0; c < c2; c++) A2[o + c] += v * W2[w + c];
          }
        }
      }
      for (let c = 0; c < c2; c++) if (A2[o + c] < 0) A2[o + c] = 0;
    }
    A3.set(B3);
    for (let i = 0; i < 36 * c2; i++) {
      const v = A2[i]; if (v === 0) continue;
      const w = i * h;
      for (let j = 0; j < h; j++) A3[j] += v * W3[w + j];
    }
    out.set(B4);
    for (let j = 0; j < h; j++) {
      let v = A3[j]; if (v <= 0) continue;
      const w = j * ncp;
      for (let k = 0; k < ncp; k++) out[k] += v * W4[w + k];
    }
    return out;
  }
  const crop = new Uint8Array(256 * 256), tmp = new Float32Array(256 * 48), sub = new Float32Array(48 * 48);
  return { input, crop, run, runCrop(bw, bh) { normalizeCrop(crop, bw, bh, tmp, sub, input); return run(); }, kind: 'js' };
}

async function wasmClassifier(L, wasmBytes) {
  const { instance } = await WebAssembly.instantiate(wasmBytes, {});
  const ex = instance.exports;
  if (ex.dims(0) !== L.c1 || ex.dims(1) !== L.c2 || ex.dims(2) !== L.h || ex.dims(3) !== L.nc)
    throw new Error('wasm 尺寸和模型不一致');
  const mem = ex.memory.buffer;
  const put = (i, arr) => new Float32Array(mem, ex.ptr(i), arr.length).set(arr);
  put(0, L.W1); put(1, L.B1); put(2, L.W2); put(3, L.B2); put(4, L.W3); put(5, L.B3); put(6, L.W4); put(7, L.B4);
  const input = new Float32Array(mem, ex.ptr(8), 576);
  const out = new Float32Array(mem, ex.ptr(9), L.ncp);
  const crop = new Uint8Array(mem, ex.ptr(10), 256 * 256);
  return { input, crop, run() { ex.classify(); return out; }, runCrop(bw, bh) { ex.run(bw, bh); return out; }, kind: 'wasm-simd' };
}

export async function loadClassifier(binBuf, wasmBytes, { forceJS = false } = {}) {
  const { meta, parts } = parseBin(binBuf);
  const L = relayout(meta, parts);
  let clf = null;
  if (wasmBytes && !forceJS) {
    try { clf = await wasmClassifier(L, wasmBytes); } catch (e) { console.warn('WASM 不可用，改用 JS：', e.message); }
  }
  if (!clf) clf = jsClassifier(L);
  clf.meta = meta;
  clf.nc = L.nc;
  return clf;
}

// 与 train.py normalize_crop 一致：中心 = 框中心，比例 = max(w,h)/20，
// 子采样点 s=(i+0.5)/2 (i=0..47)，源坐标 = c + (s-12)*sc，双线性（像素中心在 j+0.5，界外为 0），再 2x2 平均
export function normalizeCrop(crop, bw, bh, tmp, sub, out) {
  const L = Math.max(bw, bh), sc = L / 20, cx = bw / 2, cy = bh / 2;
  // 横向：每行重采样到 48 列
  for (let y = 0; y < bh; y++) {
    const row = y * bw, trow = y * 48;
    for (let i = 0; i < 48; i++) {
      const X = cx + ((i + 0.5) / 2 - 12) * sc - 0.5;
      const j = Math.floor(X), f = X - j;
      const a = j >= 0 && j < bw ? crop[row + j] : 0;
      const b = j + 1 >= 0 && j + 1 < bw ? crop[row + j + 1] : 0;
      tmp[trow + i] = a + (b - a) * f;
    }
  }
  // 纵向
  for (let i = 0; i < 48; i++) {
    const Y = cy + ((i + 0.5) / 2 - 12) * sc - 0.5;
    const j = Math.floor(Y), f = Y - j;
    const ra = j >= 0 && j < bh ? j * 48 : -1, rb = j + 1 >= 0 && j + 1 < bh ? (j + 1) * 48 : -1;
    for (let x = 0; x < 48; x++) {
      const a = ra >= 0 ? tmp[ra + x] : 0, b = rb >= 0 ? tmp[rb + x] : 0;
      sub[i * 48 + x] = a + (b - a) * f;
    }
  }
  for (let y = 0; y < 24; y++) for (let x = 0; x < 24; x++) {
    const p = (2 * y) * 48 + 2 * x;
    out[y * 24 + x] = (sub[p] + sub[p + 1] + sub[p + 48] + sub[p + 49]) * 0.25;
  }
}
