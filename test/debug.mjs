// 把一张测试图的检测结果写成 JSON，再用 test/draw.py 画出来
import fs from 'node:fs';
fs.mkdirSync(new URL('out/', import.meta.url), { recursive: true });   // 调试输出放 test/out/（不进版本库）
import path from 'node:path';
import { loadClassifier } from '../src/nn.js';
import { Grader } from '../src/engine.js';
const root = path.dirname(path.dirname(new URL(import.meta.url).pathname));
const name = process.argv[2];
const b = fs.readFileSync(path.join(root, 'test/pages', name + '.pgm'));
const m = b.subarray(0, 40).toString().match(/P5 (\d+) (\d+) 255\n/);
const w = +m[1], h = +m[2];
const img = new Uint8Array(b.buffer, b.byteOffset + m[0].length, w * h);
const ld = n => loadClassifier(fs.readFileSync(path.join(root, `model/${n}.bin`)).buffer.slice(0), fs.readFileSync(path.join(root, `model/${n}.wasm`)));
const clf = { hand: await ld('hand'), print: await ld('print') };
const g = new Grader(clf);
g.warmup();
const r = g.gradePage(img, w, h);
const s = r.scale;
const out = {
  H: r.H / s, lines: r.lines.map(L => [L.x0 / s, (L.a + L.b * L.x0) / s, L.x1 / s, (L.a + L.b * L.x1) / s]),
  questions: r.questions.map(q => ({ type: q.type, question: q.question, answer: q.answer, correct: q.correct, ms: q.ms,
    ans: q.ansBoxes.map(bb => bb.map(v => v / s)), q: q.qBoxes.map(bb => bb.map(v => v / s)), chars: q.ansChars.map(c => c.ch + ':' + c.p.toFixed(2)).join(' '), qRaw: q.qRaw })),
};
fs.writeFileSync(new URL('out/', import.meta.url).pathname + 'dbg.json', JSON.stringify(out));
console.log('H', out.H.toFixed(1), 'scale', s.toFixed(3), 'lines', out.lines.length);
for (const q of out.questions) console.log(q.type, q.question, '→', q.answer, q.correct ? '✓' : '✗', q.ms.toFixed(2) + 'ms', '|', q.chars, q.qRaw ? '| 题行=' + q.qRaw : '');
