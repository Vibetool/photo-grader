// 网页界面：读照片 → 灰度 → 判题引擎 → 在照片上标 ✓/✗ → 列出每题结果和耗时
import { loadClassifier } from './nn.js';
import { Grader } from './engine.js';
import { canonicalReading } from './numerals.js';

const $ = id => document.getElementById(id);
const PROC_LONG = 2400;     // 照片长边超过这个就先缩小（引擎内部还会按字高再缩放）
const BENCH_REPEAT = 10;    // 每题重复判几次取平均，避免浏览器计时精度不够

let grader = null, current = null;

function b64ToBuf(b64) {
  const bin = atob(b64), u = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i);
  return u.buffer;
}

async function init() {
  $('busy').textContent = '正在加载识别模型…';
  let bufs;
  if (typeof HAND_B64 !== 'undefined') bufs = [HAND_B64, PRINT_B64, HAND_WASM_B64, PRINT_WASM_B64].map(b64ToBuf);
  else {
    const get = u => fetch(u).then(r => r.ok ? r.arrayBuffer() : null).catch(() => null);
    bufs = await Promise.all(['model/hand.bin', 'model/print.bin', 'model/hand.wasm', 'model/print.wasm'].map(get));
  }
  // 手写、印刷各一个模型，各自一份 WASM（网络尺寸编译进去了）
  const hand = await loadClassifier(bufs[0], bufs[2]), print = await loadClassifier(bufs[1], bufs[3]);
  grader = new Grader({ hand, print }, { rules: rules() });
  $('busy').textContent = `模型就绪（${hand.kind === 'wasm-simd' ? 'WASM SIMD' : '纯 JS'}）`;
  // 后台预热：拿内置示例作业（和它的两个缩放/旋转变体）反复判，让 JIT 把判题代码都编译好，
  // 第一张真照片的每道题就不会因为“还没优化好”而变慢。每段最多 12ms，不卡界面
  let sample = null;
  try { const d = await loadImage(await demoBlob()); sample = { gray: d.gray, w: d.w, h: d.h }; } catch (e) { console.warn('示例图预热失败', e); }
  const steps = grader.warmupSteps(sample);
  const tick = () => {
    const t0 = performance.now();
    let r;
    do { r = steps.next(); } while (!r.done && performance.now() - t0 < 12);
    if (!r.done) setTimeout(tick, 0);
  };
  setTimeout(tick, 0);
}

async function demoBlob() {
  return typeof DEMO_B64 !== 'undefined' ? new Blob([b64ToBuf(DEMO_B64)], { type: 'image/jpeg' }) : await fetch('test/demo.jpg').then(r => r.blob());
}

function rules() { return { allowLiang: $('liang').checked, allowLingShi: $('lingshi').checked }; }

// 图片文件（Blob）用 <img> 解码：所有浏览器都会按 EXIF 方向摆正（iPhone 照片大多带“旋转 90°”标记，
// 有些 Safari 版本的 createImageBitmap 不处理它，图就横着了，找不到横线）。画布 / ImageBitmap 直接用。
async function decodeBlob(blob) {
  const url = URL.createObjectURL(blob);
  try {
    const img = new Image();
    img.src = url;
    await img.decode();
    return img;
  } finally { setTimeout(() => URL.revokeObjectURL(url), 0); }
}

async function loadImage(src) {
  const bmp = src instanceof Blob ? await decodeBlob(src) : src;
  const bw = bmp.naturalWidth || bmp.videoWidth || bmp.width, bh = bmp.naturalHeight || bmp.videoHeight || bmp.height;
  if (!bw || !bh) throw new Error('图片尺寸为 0');
  const s = Math.min(1, PROC_LONG / Math.max(bw, bh));
  const w = Math.round(bw * s), h = Math.round(bh * s);
  const cv = document.createElement('canvas');
  cv.width = w; cv.height = h;
  const ctx = cv.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(bmp, 0, 0, w, h);
  const rgba = ctx.getImageData(0, 0, w, h).data;
  const gray = new Uint8Array(w * h);
  for (let i = 0, j = 0; i < gray.length; i++, j += 4) gray[i] = (rgba[j] * 77 + rgba[j + 1] * 150 + rgba[j + 2] * 29) >> 8;
  return { cv, gray, w, h };
}

function grade() {
  if (!current || !grader) return;
  grader.rules = rules();
  const { gray, w, h } = current;
  const t0 = performance.now();
  const page = grader.preparePage(gray, w, h);
  const pageMs = performance.now() - t0;
  const qs = [];
  page.lines.forEach((L, li) => { const q = grader.gradeLine(page, L); if (q) { q.li = li; qs.push(q); } });
  // 测速：每题重复判，至少 BENCH_REPEAT 次且累计 ≥ 15ms 再取平均
  // （Safari / iPhone 的 performance.now() 只精确到 1ms，单次计时不准）
  for (const q of qs) {
    const t = performance.now();
    let n = 0, el = 0;
    do { grader.gradeLine(page, page.lines[q.li]); n++; el = performance.now() - t; } while ((n < BENCH_REPEAT || el < 15) && n < 200);
    q.msAvg = el / n;
  }
  current.result = { qs, page, pageMs };
  draw();
  list();
}

function draw() {
  const { cv, result } = current;
  const view = $('view');
  const maxW = 1600;
  const s = Math.min(1, maxW / cv.width);
  view.width = Math.round(cv.width * s); view.height = Math.round(cv.height * s);
  const ctx = view.getContext('2d');
  ctx.drawImage(cv, 0, 0, view.width, view.height);
  const k = s / result.page.scale;           // 引擎坐标 → 画布坐标
  const css = getComputedStyle(document.documentElement);
  const OK = '#1f9d55', BAD = '#d23c32';
  result.qs.forEach((q, i) => {
    const col = q.correct ? OK : BAD;
    ctx.lineWidth = Math.max(1.5, view.width / 900);
    ctx.strokeStyle = col + 'aa';
    for (const b of q.ansBoxes) {
      const xs = [b[0], b[2]].map(v => v * k), ys = [b[1], b[3]].map(v => v * k);
      ctx.strokeRect(Math.min(...xs), Math.min(...ys), Math.abs(xs[1] - xs[0]), Math.abs(ys[1] - ys[0]));
    }
    // 大勾/叉画在横线右端上方
    const fs = Math.max(20, result.page.H * k * 1.6);
    const x = q.line.x1 * k + fs * 0.3, y = q.line.y1 * k - fs * 0.15;
    ctx.font = `bold ${fs}px -apple-system, sans-serif`;
    ctx.fillStyle = col;
    ctx.textBaseline = 'bottom';
    const mx = Math.min(x, view.width - fs * 1.2);   // 勾叉和题号都要留在照片里面
    ctx.fillText(q.correct ? '✓' : '✗', mx, y);
    ctx.font = `600 ${fs * 0.42}px -apple-system, sans-serif`;
    ctx.fillText(String(i + 1), mx + fs * 0.72, y - fs * 0.55);
  });
  view.hidden = false; $('placeholder').hidden = true;
  camUI();
}

function esc(s) { return String(s).replace(/[&<>]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' }[c])); }

function list() {
  const { qs, pageMs } = current.result;
  const n = qs.length, ok = qs.filter(q => q.correct).length;
  const ms = qs.map(q => q.msAvg);
  const avg = n ? ms.reduce((a, b) => a + b, 0) / n : 0, mx = n ? Math.max(...ms) : 0;
  $('stats').innerHTML = n ? `
    <div class="stat"><b>${n}</b>题</div>
    <div class="stat" style="color:var(--ok)"><b style="color:var(--ok)">${ok}</b>对</div>
    <div class="stat" style="color:var(--bad)"><b style="color:var(--bad)">${n - ok}</b>错</div>
    <div class="stat">每题平均 <b>${avg.toFixed(2)}</b>ms · 最慢 <b>${mx.toFixed(2)}</b>ms</div>
    <div class="stat">整页预处理 ${pageMs.toFixed(0)}ms</div>` : '';
  if (!n) { $('list').innerHTML = '<div class="empty">没找到 A/B 题型的横线。请让横线和题目都拍进画面，尽量正对纸面。</div>'; return; }
  $('list').innerHTML = qs.map((q, i) => {
    const typ = q.type === 'A' ? 'A 读数' : 'B 写数';
    const shown = q.blank ? '（未作答）' : esc(q.answer || '（没认出）');
    const exp = q.type === 'A' ? q.expected : q.expected;
    const extra = q.type === 'A' && q.accepted.some(a => a.includes('两')) ? '（“二”写成“两”也算对）' : '';
    return `<div class="q">
      <div class="mark ${q.correct ? 'ok' : 'bad'}">${q.correct ? '✓' : '✗'}</div>
      <div>
        <div class="qline"><span class="ms">${q.msAvg.toFixed(2)} ms</span><span class="tag">${i + 1} · ${typ}</span>${esc(q.question)}${q.lowConfidence ? '<span class="flag">字迹潦草，建议复核</span>' : ''}${q.questionUnsure ? '<span class="flag">题目没认准，请核对</span>' : ''}</div>
        <div class="kv">学生答案：<span class="${q.correct ? '' : 'wrong'}">${shown}</span></div>
        <div class="kv">标准答案：<span>${esc(exp)}</span>${extra}</div>
      </div></div>`;
  }).join('');
}

// src：图片文件 / Blob / 画布 / ImageBitmap 都行
async function onImage(src) {
  if (!src) return;
  if (!grader) { $('busy').textContent = '模型还在加载，请稍等一下再试'; return; }
  live = false;
  $('busy').textContent = '批改中…';
  await new Promise(r => setTimeout(r, 20));
  try {
    current = await loadImage(src);
    grade();
    $('busy').textContent = '';
  } catch (e) {
    console.error(e);
    $('busy').textContent = '这张图打不开：' + e.message;
  }
  camUI();
}

$('file').addEventListener('change', e => { onImage(e.target.files[0]); e.target.value = ''; });
$('demo').addEventListener('click', async () => onImage(await demoBlob()));

// ---------- 摄像头：一个按钮直接进入实时取景，按“拍下批改” ----------
let stream = null, live = false, facing = 'environment';
let camToken = 0;   // 每次打开/关闭都加一：等权限期间用户又点了关闭或重开，晚到的旧画面要丢掉并关掉

function camUI() {
  const on = !!stream;
  $('camBox').hidden = !(on && live);
  $('camBar').hidden = !on;
  $('shoot').hidden = !live;
  $('retake').hidden = live;
  $('view').hidden = (on && live) || !current?.result;
  $('placeholder').hidden = (on && live) || !!current?.result;
  $('camOpen').textContent = on ? '关闭摄像头' : '打开摄像头';
}

function camError(e) {
  if (!window.isSecureContext) return '浏览器只允许在 https 或本机地址（localhost）下打开摄像头；现在可以先用“拍照 / 选图”';
  switch (e && e.name) {
    case 'NotAllowedError': case 'SecurityError': return '没有摄像头权限：请在地址栏旁边的权限设置里允许使用摄像头，再点一次“打开摄像头”';
    case 'NotFoundError': case 'OverconstrainedError': return '没找到可用的摄像头，可以用“拍照 / 选图”';
    case 'NotReadableError': case 'AbortError': return '摄像头被别的程序占用了，关掉它再试';
    default: return '打不开摄像头：' + (e && e.message || e);
  }
}

async function startCamera() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) { $('busy').textContent = camError(null); return; }
  stopCamera();
  const my = ++camToken;
  $('busy').textContent = '正在打开摄像头…';
  let s;
  try {
    // 要尽量高的分辨率：整页作业里的字只有几十个像素高
    try {
      s = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: { facingMode: { ideal: facing }, width: { ideal: 3840 }, height: { ideal: 2160 } },
      });
    } catch (e) {
      if (e && (e.name === 'NotAllowedError' || e.name === 'SecurityError') || my !== camToken) throw e;
      s = await navigator.mediaDevices.getUserMedia({ audio: false, video: { facingMode: facing } });  // 个别机型不接受分辨率约束
    }
  } catch (e) {
    if (my !== camToken) return;
    console.warn(e); $('busy').textContent = camError(e); camUI(); return;
  }
  if (my !== camToken) { for (const t of s.getTracks()) t.stop(); return; }   // 等权限期间被关掉或重开了
  stream = s;
  for (const t of stream.getVideoTracks()) t.addEventListener('ended', () => {
    if (!stream || !stream.getVideoTracks().includes(t)) return;
    stopCamera();
    $('busy').textContent = '摄像头断开了（比如切到了别的应用），点“打开摄像头”重新打开';
  });
  const v = $('video');
  v.srcObject = stream;
  try { await v.play(); } catch (e) { /* autoplay+muted 一般不会失败 */ }
  if (my !== camToken) return;
  live = true;
  $('busy').textContent = '';
  camUI();
  $('camBox').scrollIntoView({ block: 'start', behavior: 'smooth' });
  // 有多个摄像头（手机前后摄）才显示“切换镜头”
  try { const ds = await navigator.mediaDevices.enumerateDevices(); $('flip').hidden = ds.filter(d => d.kind === 'videoinput').length < 2; } catch { $('flip').hidden = true; }
}

function stopCamera() {
  camToken++;
  if (stream) for (const t of stream.getTracks()) t.stop();
  stream = null; live = false;
  $('video').srcObject = null;
  camUI();
}

async function shoot() {
  const v = $('video');
  if (!stream || !v.videoWidth) return;
  // 先把当前画面定格下来（立刻有反馈），再尽量用 ImageCapture 拍一张全分辨率照片
  const c = document.createElement('canvas');
  c.width = v.videoWidth; c.height = v.videoHeight;
  c.getContext('2d').drawImage(v, 0, 0);
  let src = c;
  const track = stream.getVideoTracks()[0];
  if (typeof ImageCapture !== 'undefined' && track) {
    try {
      const blob = await Promise.race([new ImageCapture(track).takePhoto(), new Promise((_, rej) => setTimeout(() => rej(new Error('timeout')), 2500))]);
      const bmp = await createImageBitmap(blob);
      if (bmp.width * bmp.height > c.width * c.height) src = bmp;
    } catch (e) { /* 不支持或失败就用视频帧 */ }
  }
  await onImage(src);
  c.width = c.height = 0;          // 释放大画布（iOS Safari 画布内存上限较低）
  if (src.close) src.close();
}

$('camOpen').addEventListener('click', () => stream ? stopCamera() : startCamera());
$('camClose').addEventListener('click', stopCamera);
$('shoot').addEventListener('click', shoot);
$('video').addEventListener('click', shoot);   // 点画面也能拍
$('retake').addEventListener('click', () => { live = true; camUI(); $('camBox').scrollIntoView({ block: 'start', behavior: 'smooth' }); });
$('flip').addEventListener('click', () => { facing = facing === 'environment' ? 'user' : 'environment'; startCamera(); });
window.addEventListener('pagehide', stopCamera);
for (const id of ['liang', 'lingshi']) $(id).addEventListener('change', () => { if (current) grade(); });

// ---------- 练习卷 ----------
function randNum(lo, hi) {
  const n = lo + Math.floor(Math.random() * (hi - lo + 1));
  let s = String(1 + Math.floor(Math.random() * 9));
  for (let i = 1; i < n; i++) s += Math.random() < 0.35 ? '0' : String(1 + Math.floor(Math.random() * 9));
  return s;
}
$('mksheet').addEventListener('click', () => {
  const rows = [];
  for (let i = 1; i <= 10; i++) {
    if (i % 2) rows.push(`<div class="row">${i}. ${randNum(5, 10)} 读作<span class="u" style="min-width:${15}em"></span></div>`);
    else rows.push(`<div class="row">${i}. ${canonicalReading(randNum(5, 10)).replace(/二(?=[千百])/g, () => Math.random() < 0.5 ? '两' : '二')}<span class="b-line"></span></div>`);
  }
  $('sheet').innerHTML = `<div class="sheet-page"><h2>读数和写数练习　　姓名________</h2>${rows.join('')}</div>`;
  window.print();
});

init().catch(e => { console.error(e); $('busy').textContent = '模型加载失败：' + e.message; });
