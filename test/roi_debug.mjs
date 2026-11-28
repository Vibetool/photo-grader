// 导出某题所有 ROI 的二值图和识别出的字框：node test/roi_debug.mjs <图名> <横线序号>
import fs from 'node:fs';
fs.mkdirSync(new URL('out/', import.meta.url), { recursive: true });   // 调试输出放 test/out/（不进版本库）
import path from 'node:path';
import { loadClassifier } from '../src/nn.js';
import { Grader } from '../src/engine.js';
const root = path.dirname(path.dirname(new URL(import.meta.url).pathname));
const [name, qi] = [process.argv[2], +process.argv[3]];
const b = fs.readFileSync(path.join(root, 'test', process.env.SET || 'pages', name + '.pgm'));
const m = b.subarray(0, 40).toString().match(/P5 (\d+) (\d+) 255\n/);
const w = +m[1], h = +m[2];
const img = new Uint8Array(b.buffer, b.byteOffset + m[0].length, w * h);
const ld = n => loadClassifier(fs.readFileSync(path.join(root, `model/${n}.bin`)).buffer.slice(0), fs.readFileSync(path.join(root, `model/${n}.wasm`)));
const clf = { hand: await ld('hand'), print: await ld('print') };
const g = new Grader(clf);
const page = g.preparePage(img, w, h);
g.debugRois = [];
const origDecode = g.decode.bind(g);
const decs = [];
g.decode = (roi, comps, mode) => { const d = origDecode(roi, comps, mode); decs.push({ roi: g.debugRois.indexOf(roi), mode, chars: d.chars.map(c => [c.x0, c.y0, c.x1, c.y1, c.ch, +c.p.toFixed(2)]), prims: d.prims.map(p => [p.x0, p.y0, p.x1, p.y1]) }); return d; };
const r = g.gradeLine(page, page.lines[qi]);
const out = { rois: g.debugRois.map(R => ({ W: R.W, H: R.H, bin: Array.from(R.bin) })), decs, res: r && { type: r.type, question: r.question, answer: r.answer, correct: r.correct, qRaw: r.qRaw } };
fs.writeFileSync(new URL('out/', import.meta.url).pathname + 'roidbg.json', JSON.stringify(out));
console.log(JSON.stringify(out.res));
for (const d of decs) console.log('roi', d.roi, d.mode, d.chars.map(c => c[4] + c[5]).join(' '));
