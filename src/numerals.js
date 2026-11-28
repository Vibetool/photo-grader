// 大数读法规则（人教版小学四年级“亿以内/亿以上数的读法”）：
//   从高位起按级读，亿级、万级后面加“亿”“万”；每级末尾的 0 不读；
//   其它数位上连续几个 0 只读一个“零”；整个数开头的“一十”读作“十”。
const D = '零一二三四五六七八九';
const UNIT = ['', '十', '百', '千'];
const GROUP = ['', '万', '亿', '万亿'];

export const DEFAULT_RULES = {
  allowLiang: true,     // 千、百位以及单独的“2万/2亿”允许写“两”
  allowLingShi: false,  // 中间的“零一十”允许写成“零十”（教材写法是“零一十”）
};

// 返回 token 数组：{c, liang?}；liang=true 表示这个“二”可以换成“两”
function canonTokens(num) {
  num = String(num).replace(/^0+/, '');
  if (!num) return [{ c: '零' }];
  const groups = [];
  for (let i = num.length; i > 0; i -= 4) groups.unshift(num.slice(Math.max(0, i - 4), i).padStart(4, '0'));
  const out = [];
  let pendingZero = false, started = false;
  groups.forEach((g, gi) => {
    const gIdx = groups.length - 1 - gi;
    const nonzero = [...g].filter(ch => ch !== '0').length;
    let any = false;
    const lastNZ = Math.max(g.lastIndexOf('1'), g.lastIndexOf('2'), g.lastIndexOf('3'), g.lastIndexOf('4'),
      g.lastIndexOf('5'), g.lastIndexOf('6'), g.lastIndexOf('7'), g.lastIndexOf('8'), g.lastIndexOf('9'));
    for (let p = 0; p < 4; p++) {
      const d = +g[p], unit = 3 - p;
      // 每级末尾的 0 不读；级首、级中间的 0（以及整级全 0）合读一个“零”
      if (d === 0) { if (started && (p < lastNZ || lastNZ < 0)) pendingZero = true; continue; }
      if (pendingZero) { out.push({ c: '零', zero: true }); pendingZero = false; }
      const liang = d === 2 && (unit >= 2 || (unit === 0 && gIdx > 0 && nonzero === 1));
      out.push({ c: D[d], d, unit, liang, first: !started });
      if (unit) out.push({ c: UNIT[unit] });
      started = true; any = true;
    }
    if (any && gIdx > 0) out.push({ c: GROUP[gIdx] });
  });
  // 开头的“一十”读“十”
  if (out[0].d === 1 && out[0].unit === 1) out.shift();
  return out;
}

export function canonicalReading(num) {
  return canonTokens(num).map(t => t.c).join('');
}

// 所有判为正确的写法
export function acceptedReadings(num, rules = DEFAULT_RULES) {
  const toks = canonTokens(num);
  let outs = [''];
  for (let i = 0; i < toks.length; i++) {
    const t = toks[i];
    let opts = [t.c];
    if (t.liang && rules.allowLiang) opts.push('两');
    // “零一十” → 也接受“零十”
    if (rules.allowLingShi && t.d === 1 && t.unit === 1 && i > 0 && toks[i - 1].zero) opts.push('');
    const next = [];
    for (const o of outs) for (const p of opts) next.push(o + p);
    outs = next;
  }
  return [...new Set(outs)];
}

const VAL = { 零: 0, 〇: 0, 一: 1, 二: 2, 两: 2, 三: 3, 四: 4, 五: 5, 六: 6, 七: 7, 八: 8, 九: 9 };
const UVAL = { 十: 10n, 百: 100n, 千: 1000n };

// 把汉字数字解析成阿拉伯数字串；不合规范（读法和解析结果对不上）返回 null
export function parseChinese(s) {
  if (!s || /[^零〇一二两三四五六七八九十百千万亿]/.test(s)) return null;
  let total = 0n, section = 0n, num = -1n, wanPart = 0n;
  for (const ch of s) {
    if (ch === '零' || ch === '〇') { num = -1n; continue; }
    if (ch in VAL) { num = BigInt(VAL[ch]); continue; }
    if (ch in UVAL) {
      section += (num < 0n ? 1n : num) * UVAL[ch];
      num = -1n; continue;
    }
    if (num > 0n) section += num;
    num = -1n;
    if (ch === '万') { wanPart += section * 10000n; section = 0n; }
    else if (ch === '亿') { total = (total + wanPart + section) * 100000000n; wanPart = 0n; section = 0n; }
  }
  if (num > 0n) section += num;
  const n = (total + wanPart + section).toString();
  // 只认规范读法（含两/二互换），防止题目识别出错时给出错误标准答案
  const ok = acceptedReadings(n, { allowLiang: true, allowLingShi: true });
  return ok.includes(s) ? n : null;
}
