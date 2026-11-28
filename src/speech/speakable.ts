// Turn on-screen notation into text a speech engine reads correctly, per language,
// and split it into utterance-sized chunks without breaking numbers like 31.6 or 2.1.

import type { Lang } from '../i18n/types';

interface Words {
  minus: string;
  infinity: string;
  sci: (mantissa: string, exp: number) => string;
  power: (n: string) => string;
  range: string;
  fraction: (a: string, b: string) => string;
  shape: (a: string, b: string) => string;
  plus: string;
  or: string;
  divided: string;
  and: string;
  approx: string;
  equals: string;
  ms: string;
  by: string;
  times: string;
  sqrt: string;
  arrow: string;
  /** a → b → c */
  chain3: (a: string, b: string, c: string) => string;
  transpose: string;
  qk: string;
  model: string;
}

const W: Record<Lang, Words> = {
  en: {
    minus: 'minus ',
    infinity: 'infinity',
    sci: (m, e) => `${m} times ten to the ${e < 0 ? 'minus ' : ''}${Math.abs(e)}`,
    power: (n) => ` to the power of ${n}`,
    range: ' to ',
    fraction: (a, b) => `${a} over ${b}`,
    shape: (a, b) => `${a} by ${b}`,
    plus: ' plus ',
    or: ' or ',
    divided: ' divided by ',
    and: ' and ',
    approx: ' approximately ',
    equals: ' equals ',
    ms: ' milliseconds',
    by: ' by ',
    times: ' times ',
    sqrt: ' square root of ',
    arrow: ' to ',
    chain3: (a, b, c) => `${a} to ${b} to ${c}`,
    transpose: ' transpose ',
    qk: ' q dot k transpose ',
    model: 'Kun 2.5, 0.5 B',
  },
  zh: {
    minus: '负',
    infinity: '无穷',
    sci: (m, e) => `${m} 乘以 10 的${e < 0 ? '负' : ''}${Math.abs(e)}次方`,
    power: (n) => `的${n}次方`,
    range: '到',
    fraction: (a, b) => `${b}分之${a}`,
    shape: (a, b) => `${a}乘${b}`,
    plus: ' 加 ',
    or: '或',
    divided: ' 除以 ',
    and: '和',
    approx: '约等于',
    equals: '等于',
    ms: ' 毫秒',
    by: '乘',
    times: ' 乘 ',
    sqrt: '根号',
    arrow: '到',
    chain3: (a, b, c) => `${a}到${b}再到${c}`,
    transpose: ' 转置 ',
    qk: ' q 点乘 k 的转置 ',
    model: '困 2.5 0.5 B',
  },
  ja: {
    minus: 'マイナス',
    infinity: '無限大',
    sci: (m, e) => `${m} かける 10 の${e < 0 ? 'マイナス' : ''}${Math.abs(e)}乗`,
    power: (n) => `の${n}乗`,
    range: 'から',
    fraction: (a, b) => `${b}分の${a}`,
    shape: (a, b) => `${a}かける${b}`,
    plus: ' たす ',
    or: '・',
    divided: ' 割る ',
    and: 'と',
    approx: 'およそ',
    equals: 'イコール',
    ms: ' ミリ秒',
    by: 'かける',
    times: ' かける ',
    sqrt: 'ルート',
    arrow: 'から',
    chain3: (a, b, c) => `${a}から${b}、そして${c}`,
    transpose: ' 転置 ',
    qk: ' q と k 転置の内積 ',
    model: 'クン 2.5 0.5 B',
  },
};

/** How "Qwen" is pronounced ("Kun"), written so each language's voice says it that way. */
// Chinese uses 困 (kùn, fourth tone).
const QWEN_SAYS: Record<Lang, string> = { en: 'Kun', zh: '困', ja: 'クン' };

const CN_DIGITS = '零一二三四五六七八九';
const CN_SMALL = ['', '十', '百', '千'];
const CN_BIG = ['', '万', '亿', '万亿'];

/** Non-negative integer string → Chinese reading: 151936 → 十五万一千九百三十六, 10 → 十. */
function cnInteger(digits: string): string {
  const d = digits.replace(/^0+(?=\d)/, '');
  if (d === '0') return '零';
  if (d.length > 16) return Array.from(d, (c) => CN_DIGITS[+c]).join('');
  const groups: string[] = [];
  for (let end = d.length; end > 0; end -= 4) groups.unshift(d.slice(Math.max(0, end - 4), end));
  let out = '';
  let pendingZero = false;
  groups.forEach((g, gi) => {
    const big = CN_BIG[groups.length - 1 - gi];
    if (/^0+$/.test(g)) {
      pendingZero = out !== '';
      return;
    }
    let part = '';
    let zero = false;
    const p = g.padStart(4, '0');
    for (let i = 0; i < 4; i++) {
      const n = +p[i];
      if (n === 0) {
        zero = part !== '' || (out !== '' && i > 0);
        continue;
      }
      if (zero || (pendingZero && part === '')) part += '零';
      zero = false;
      pendingZero = false;
      part += CN_DIGITS[n] + CN_SMALL[3 - i];
    }
    if (out !== '' && p[0] === '0' && !part.startsWith('零')) part = '零' + part;
    out += part + big;
  });
  return out.replace(/^一十/, '十');
}

/** Any decimal string → Chinese: -0.52 → 负零点五二. Digits after the point are read one by one. */
export function cnNumber(num: string): string {
  const neg = num.startsWith('-') || num.startsWith('−');
  const [int, frac] = num.replace(/^[-−]/, '').replace(/,/g, '').split('.');
  let out = cnInteger(int || '0');
  if (frac) out += '点' + Array.from(frac, (c) => CN_DIGITS[+c]).join('');
  return (neg ? '负' : '') + out;
}

/** A number standing on its own (not part of c2, L24, 0.5B, model names, …). */
const NUM = /(?<![A-Za-z\d.,])-?\d{1,3}(?:,\d{3})+(?:\.\d+)?(?![A-Za-z\d]|\.\d)|(?<![A-Za-z\d.,])-?\d+(?:\.\d+)?(?![A-Za-z\d]|\.\d)/g;

const SUPER: Record<string, string> = { '⁰': '0', '¹': '1', '²': '2', '³': '3', '⁴': '4', '⁵': '5', '⁶': '6', '⁷': '7', '⁸': '8', '⁹': '9' };

export function speakable(text: string, lang: Lang): string {
  const w = W[lang];
  let s = text;
  // Names and fixed notation first, so later rules do not take them apart.
  s = s.replace(/Qwen\s?2\.5-0\.5B/g, w.model).replace(/Qwen\s?2\.5/g, `${QWEN_SAYS[lang]} 2.5`).replace(/Qwen/g, QWEN_SAYS[lang]);
  // Matrix shapes: "5 × 896", "5 x 8", "[5, 8]" → rows by columns.
  s = s.replace(/\[\s*(\d[\d,]*)\s*,\s*(\d[\d,]*)\s*\]/g, (m, a: string, b: string) =>
    /,\d{3}/.test(a + b) && !/,\s/.test(m) ? m : w.shape(a, b),
  );
  s = s.replace(/(\d[\d,]*(?:\.\d+)?)\s*[×xX]\s*(\d[\d,]*(?:\.\d+)?)/g, (_, a: string, b: string) => w.shape(a, b));
  s = s.replace(/q·kᵀ/g, w.qk);
  // Scientific notation: 3.2e-5, 0.0e+0
  s = s.replace(/(-?\d+(?:\.\d+)?)e([+-]?\d+)\b/gi, (_, m: string, e: string) => {
    const mant = Number(m);
    const exp = Number(e);
    if (mant === 0) return '0';
    if (exp === 0) return m;
    return w.sci(m.replace(/\.0+$/, ''), exp);
  });
  // Infinity, then minus signs that belong to numbers (not hyphens inside words or ranges).
  s = s.replace(/[−-]∞/g, w.minus + w.infinity).replace(/∞/g, w.infinity);
  s = s.replace(/(^|[\s(（[:：,，=])[−-](?=\d)/g, `$1${w.minus}`);
  s = s.replace(/−/g, w.minus);
  // Superscript powers: e² → e to the power of 2
  s = s.replace(/[⁰¹²³⁴⁵⁶⁷⁸⁹]+/g, (m) => w.power(Array.from(m, (c) => SUPER[c]).join('')));
  // Ranges 1–4 and fractions/positions 1/24 (no spaces) vs division with spaces.
  s = s.replace(/(\d)\s*[–—]\s*(\d)/g, `$1${w.range}$2`);
  s = s.replace(/(\d+)\/(\d+)/g, (_, a: string, b: string) => w.fraction(a, b));
  s = s.replace(/\s\+\s/g, w.plus);
  s = s.replace(/\s\/\s/g, w.divided);
  s = s.replace(/\s*\/\s*(?=√)/g, w.divided);
  s = s.replace(/\b([a-zA-Z])\/([a-zA-Z])\b/g, `$1${w.and}$2`);
  // Remaining word/word (yes/no, key/value, 是/否, キー/バリュー) means "or".
  s = s.replace(/([^\s\d/])\/([^\s\d/])/gu, `$1${w.or}$2`);
  s = s.replace(/ᵀ/g, w.transpose).replace(/√/g, w.sqrt);
  s = s.replace(/≈/g, w.approx).replace(/\s=\s/g, w.equals);
  s = s.replace(/([^\s→]+)\s*→\s*([^\s→]+)\s*→\s*([^\s→。，、；;,.]+)/g, (_, a: string, b: string, c: string) => w.chain3(a, b, c));
  s = s.replace(/→/g, w.arrow).replace(/×/g, w.by).replace(/\s@\s/g, w.times);
  s = s.replace(/(\d)\s?ms\b/g, `$1${w.ms}`);
  s = numbersFor(s, lang);
  return s
    .replace(/<unk>/g, ' unk ')
    .replace(/[Ġ␣]/g, ' ')
    .replace(/[[\]]/g, ' ')
    .replace(/[·|_]/g, ' ')
    .replace(/[—–]/g, ', ')
    .replace(/["`]/g, '')
    .replace(/(?<![A-Za-z])'|'(?![A-Za-z])/g, '') // quote marks, but keep apostrophes (Kun's)
    .replace(/\s+/g, ' ')
    .trim();
}

/** Make every number explicit for the target voice. */
function numbersFor(s: string, lang: Lang): string {
  if (lang === 'zh') {
    // 31.6% → 百分之三十一点六; then every other free-standing number in Chinese characters.
    s = s.replace(/(-?\d+(?:\.\d+)?)\s?%/g, (_, n: string) => '百分之' + cnNumber(n));
    s = s.replace(NUM, (n) => cnNumber(n));
    return s.replace(/负\s+/g, '负');
  }
  if (lang === 'ja') {
    // Japanese voices read Arabic numerals well; spell out the symbols and drop thousands separators.
    s = s.replace(/(\d),(?=\d{3}\b)/g, '$1');
    return s.replace(/(\d)\s?%/g, '$1パーセント');
  }
  // English: "31.6%" → "31.6 percent" so no voice reads the sign oddly.
  return s.replace(/(\d)\s?%/g, '$1 percent');
}

/**
 * Split into sentence-sized chunks (Chrome cuts off single utterances longer than ~15 s).
 * A '.' only ends a sentence when whitespace or the end follows, so 31.6, 2.1 and 0.665 stay whole.
 */
export function chunks(text: string): string[] {
  return text
    .split(/(?<=[!?。！？；;])\s*|(?<=\.)(?=\s|$)\s*/)
    .map((t) => t.trim())
    .filter(Boolean);
}
