// 在合成测试照片上跑判题引擎，统计：题目检出率、题目识别率、判对错准确率、误判对/误判错、每题耗时
import fs from 'node:fs';
fs.mkdirSync(new URL('out/', import.meta.url), { recursive: true });   // 调试输出放 test/out/（不进版本库）
import path from 'node:path';
import { loadClassifier } from '../src/nn.js';
import { Grader } from '../src/engine.js';

const root = path.dirname(path.dirname(new URL(import.meta.url).pathname));
const args = process.argv.slice(2);
const dir = path.join(root, 'test', args.find(a => !a.startsWith('--')) || 'pages');
const forceJS = args.includes('--js');
const verbose = args.includes('-v');
const tauArg = args.find(a => a.startsWith('--tau='));

function readPGM(file) {
  const b = fs.readFileSync(file);
  let i = 0, fields = [];
  while (fields.length < 4) {
    while (b[i] === 0x20 || b[i] === 0x0a) i++;
    let s = i; while (b[i] !== 0x20 && b[i] !== 0x0a) i++;
    fields.push(b.subarray(s, i).toString());
  }
  i++;
  return { w: +fields[1], h: +fields[2], data: new Uint8Array(b.buffer, b.byteOffset + i, +fields[1] * +fields[2]) };
}

const argv = (k, d) => (args.find(a => a.startsWith(`--${k}=`)) || `--${k}=${d}`).slice(k.length + 3);
const load = p => loadClassifier(fs.readFileSync(path.join(root, p)).buffer.slice(0), forceJS ? null : fs.readFileSync(path.join(root, p.replace(/\.bin$/, '.wasm'))), { forceJS });
const clf = { hand: await load(argv('hand', 'model/hand.bin')), print: await load(argv('print', 'model/print.bin')) };
clf.kind = clf.hand.kind;
const optArg = args.find(a => a.startsWith('--opts='));
const gopts = optArg ? JSON.parse(optArg.slice(7)) : {};
if (tauArg) gopts.tau = +tauArg.split('=')[1];
const grader = new Grader(clf, gopts);
const files = fs.readdirSync(dir).filter(f => f.endsWith('.pgm')).sort();
// 和网页里一样预热：网页用内置示例图（就是 pages 里的 page_1_012）和它的两个变体
{
  const f0 = files.includes('page_1_012.pgm') ? 'page_1_012.pgm' : files[0];
  const s0 = f0 ? readPGM(path.join(dir, f0)) : null;
  grader.warmup(s0 && { gray: s0.data, w: s0.w, h: s0.h });
}
console.log('推理后端:', clf.kind);

const S = { gt: 0, found: 0, typeOk: 0, qOk: 0, verdictOk: 0, TA: 0, TR: 0, FA: 0, FR: 0, extra: 0, byType: {} };
const times = [], pageTimes = [], calls = [], cpus = [], slow = [], firstTimes = [];
const fails = [];
const margins = { good: [], bad: [] };
const featRows = [];
for (const f of files) {
  const img = readPGM(path.join(dir, f));
  const gt = JSON.parse(fs.readFileSync(path.join(dir, f.replace('.pgm', '.json')), 'utf8'));
  const r = grader.gradePage(img.data, img.w, img.h);
  pageTimes.push(r.pageMs);
  for (const q of r.questions) firstTimes.push(q.ms);        // 每题第一次判的耗时（用户拍完照真正等的就是它）
  // 计时：每题重复 5 次取最短墙钟时间（机器忙时被抢占的那几次不算），另记 CPU 时间
  const page = grader.preparePage(img.data, img.w, img.h);
  for (const q of r.questions) {
    let best = 1e9;
    const c0 = process.cpuUsage();
    for (let k = 0; k < 5; k++) { const t = performance.now(); grader.gradeLine(page, page.lines[q.li]); best = Math.min(best, performance.now() - t); }
    const c = process.cpuUsage(c0);
    q.msMin = best; q.cpuMs = (c.user + c.system) / 1000 / 5;
  }
  const used = new Set();
  const Hph = r.H / r.scale;
  for (const q of gt.questions) {
    S.gt++;
    const bt = (S.byType[q.type] ||= { n: 0, ok: 0 });
    bt.n++;
    const [gx0, gy0, gx1, gy1] = q.line_img;
    const gym = (gy0 + gy1) / 2;
    let best = null, bd = 1e9;
    r.questions.forEach((d, k) => {
      if (used.has(k)) return;
      const x0 = d.line.x0 / r.scale, x1 = d.line.x1 / r.scale, ym = (d.line.y0 + d.line.y1) / 2 / r.scale;
      const ov = Math.min(x1, gx1) - Math.max(x0, gx0);
      const dy = Math.abs(ym - gym);
      if (ov > 0.5 * (gx1 - gx0) && dy < 0.6 * Hph && dy < bd) { bd = dy; best = k; }
    });
    if (best === null) { fails.push([f, q.type, q.question, '未检出']); continue; }
    used.add(best);
    const d = r.questions[best];
    S.found++;
    times.push(d.msMin); cpus.push(d.cpuMs); calls.push(d.calls); slow.push([d.msMin, f, 'L' + d.li, d.type, d.calls, d.nPrims]);
    if (d.type !== q.type) { fails.push([f, q.type, q.question, '题型错为 ' + d.type]); continue; }
    S.typeOk++;
    const qGood = q.type === 'A' ? d.question === q.question : d.question === q.question;
    if (!qGood) { fails.push([f, q.type, q.question, '题目读成 ' + d.question + (d.qRaw ? ' 题行=' + d.qRaw : '')]); continue; }
    S.qOk++;
    if (!d.blank && isFinite(d.margin)) (q.correct ? margins.good : margins.bad).push(d.margin);
    if (d.feats) featRows.push({ ...d.feats, y: q.correct ? 1 : 0, type: q.type });
    if (d.correct === q.correct) { S.verdictOk++; bt.ok++; q.correct ? S.TA++ : S.TR++; }
    else {
      q.correct ? S.FR++ : S.FA++;
      fails.push([f, 'L' + d.li, q.type, q.question, `${q.correct ? '误判错' : '误判对'} 写的=${q.written} 识别=${d.answer} raw=${d.rawText ?? ''} margin=${d.margin?.toFixed(2)} prims=${d.nPrims}`]);
    }
  }
  S.extra += r.questions.length - used.size;
  r.questions.forEach((d, k) => { if (!used.has(k) && verbose) fails.push([f, 'L' + d.li, d.type, d.question, 'EXTRA 多检 line=' + [d.line.x0, d.line.y0, d.line.x1].map(v => Math.round(v / r.scale)).join(',')]); });
}
times.sort((a, b) => a - b);
const pct = p => times[Math.min(times.length - 1, Math.floor(times.length * p))]?.toFixed(3);
const mean = a => a.reduce((s, v) => s + v, 0) / a.length;
console.log(`测试图 ${files.length} 张，题目 ${S.gt} 道`);
console.log(`检出 ${S.found}/${S.gt}  题型对 ${S.typeOk}  题目读对 ${S.qOk}  多检 ${S.extra}`);
console.log(`判定正确 ${S.verdictOk}/${S.gt} = ${(100 * S.verdictOk / S.gt).toFixed(2)}%   (题目读对的题里 ${(100 * S.verdictOk / S.qOk).toFixed(2)}%)`);
console.log(`  对→判对 ${S.TA}  错→判错 ${S.TR}  错→误判对 ${S.FA}  对→误判错 ${S.FR}`);
for (const [t, v] of Object.entries(S.byType)) console.log(`  ${t} 题型: ${v.ok}/${v.n}`);
console.log(`每题 CPU 时间(ms): 平均 ${mean(cpus).toFixed(3)}`);
console.log(`每题耗时(ms, 5次取最短): 平均 ${mean(times).toFixed(3)}  中位 ${pct(0.5)}  p95 ${pct(0.95)}  最大 ${times.at(-1)?.toFixed(3)}   平均网络调用 ${mean(calls).toFixed(1)} 次/题`);
{
  const f = [...firstTimes].sort((a, b) => a - b), fp = p => f[Math.min(f.length - 1, Math.floor(f.length * p))]?.toFixed(3);
  console.log(`每题耗时(ms, 第一次判): 平均 ${mean(f).toFixed(3)}  中位 ${fp(0.5)}  p95 ${fp(0.95)}  最大 ${f.at(-1)?.toFixed(3)}   超过 2ms 的 ${f.filter(v => v > 2).length}/${f.length} 题`);
}
if (args.includes('--slow')) console.log('最慢:', slow.sort((a, b) => b[0] - a[0]).slice(0, 8).map(x => x.map(v => typeof v === 'number' ? +v.toFixed(2) : v).join(' ')).join('\n  '));
console.log(`整页预处理(ms): 平均 ${mean(pageTimes).toFixed(1)}`);
const q = (a, p) => { a = a.slice().sort((x, y) => x - y); return a.length ? a[Math.min(a.length - 1, Math.floor(a.length * p))].toFixed(2) : '-'; };
console.log(`margin 正确答案: p50 ${q(margins.good, .5)} p80 ${q(margins.good, .8)} p90 ${q(margins.good, .9)} p95 ${q(margins.good, .95)} | 错误答案: p5 ${q(margins.bad, .05)} p10 ${q(margins.bad, .1)} p20 ${q(margins.bad, .2)} p50 ${q(margins.bad, .5)}`);
if (args.includes('--feats')) fs.writeFileSync(path.join(root, 'test', 'feats.json'), JSON.stringify(featRows));
if (args.includes('--margins')) fs.writeFileSync(new URL('out/', import.meta.url).pathname + 'margins.json', JSON.stringify(margins));
if (verbose || fails.length < 40) for (const x of fails) console.log('  ✗', x.join(' | '));
