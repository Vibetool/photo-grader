// 构建：
//   node build.mjs          按 model/hand.bin、model/print.bin 的网络尺寸各编译一个 WASM（尺寸是编译期常量，最快）
//   node build.mjs --html   另外把 page.html + JS + 两个模型 + WASM + 示例图内联成单文件 index.html
//                           （网站首页就是它：只有一个请求、离线可用；开发时打开 page.html，按模块加载 src/）
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';

const root = path.dirname(new URL(import.meta.url).pathname);

function meta(bin) {
  const hl = bin.readUInt32LE(0);
  return JSON.parse(bin.subarray(4, 4 + hl).toString());
}

function compile(name) {
  const bin = fs.readFileSync(path.join(root, `model/${name}.bin`));
  const m = meta(bin);
  const out = path.join(root, `model/${name}.wasm`);
  execFileSync('python3', ['-m', 'ziglang', 'cc', '--target=wasm32-freestanding', '-O3', '-msimd128', '-nostdlib',
    `-DC1=${m.c1}`, `-DC2=${m.c2}`, `-DH=${m.h}`, `-DNC=${m.nc}`,
    '-Wl,--no-entry', '-Wl,--export=classify', '-Wl,--export=run', '-Wl,--export=ptr', '-Wl,--export=dims',
    '-Wl,--export-memory', '-Wl,--strip-all', '-o', out, path.join(root, 'src/nn.c')], { stdio: 'inherit' });
  console.log(`${name}: wasm ${fs.statSync(out).size} B, 模型 ${bin.length} B, 网络 c1=${m.c1} c2=${m.c2} h=${m.h}`);
  return { bin, wasm: fs.readFileSync(out) };
}

const hand = compile('hand'), print = compile('print');

if (process.argv.includes('--html')) {
  // 把 ES 模块拼成一个普通脚本：去掉 import/export
  const strip = f => fs.readFileSync(path.join(root, 'src', f), 'utf8')
    .replace(/^import .*$/mg, '').replace(/^export (async function|function|class|const|let)/mg, '$1');
  const js = ['numerals.js', 'nn.js', 'engine.js', 'app.js'].map(strip).join('\n');
  const b64 = b => b.toString('base64');
  const html = fs.readFileSync(path.join(root, 'page.html'), 'utf8')
    .replace('<script type="module" src="src/app.js"></script>', () =>
      `<script>\nconst HAND_B64="${b64(hand.bin)}";\nconst PRINT_B64="${b64(print.bin)}";\n` +
      `const HAND_WASM_B64="${b64(hand.wasm)}";\nconst PRINT_WASM_B64="${b64(print.wasm)}";\n` +
      `const DEMO_B64="${b64(fs.readFileSync(path.join(root, 'test/demo.jpg')))}";\n${js}\n</script>`);
  if (html.includes('src="src/app.js"')) throw new Error('page.html 里没找到要替换的 <script> 标签');
  fs.writeFileSync(path.join(root, 'index.html'), html);
  console.log('index.html', (html.length / 1024).toFixed(0), 'KB');
}
