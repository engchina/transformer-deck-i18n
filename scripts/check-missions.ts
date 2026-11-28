// Renders every stage of every mission in every language and checks the texts:
// stage counts match, all {placeholders} are filled, options are 4, nothing is empty.
// Run: npm run check
import { fill, resolveDict } from '../src/i18n';
import { en } from '../src/i18n/en';
import { ja } from '../src/i18n/ja';
import { zh } from '../src/i18n/zh';
import type { Lang } from '../src/i18n/types';
import { MISSIONS, buildBase, buildCtx } from '../src/missions/missions';
import { chunks, speakable } from '../src/speech/speakable';

const base = buildBase();
let problems = 0;
const fail = (msg: string) => {
  problems++;
  console.error('  ✗ ' + msg);
};

for (const [lang, partial] of [['en', en], ['zh', zh], ['ja', ja]] as const) {
  const d = resolveDict(lang as Lang);
  console.log(`\n=== ${lang} ===`);
  for (const k of Object.keys(en.ui) as (keyof typeof en.ui)[]) {
    if (lang !== 'en' && !(partial.ui && k in partial.ui) && k !== 'credit') fail(`ui.${k} missing (falls back to English)`);
  }
  MISSIONS.forEach((m, i) => {
    const mt = d.missions[i];
    const raw = partial.missions?.[i];
    if (!raw) return fail(`mission ${i + 1} missing`);
    if (raw.stages?.length !== m.stages.length) fail(`mission ${i + 1}: ${raw.stages?.length} captions for ${m.stages.length} stages`);
    if (raw.options?.length !== 4) fail(`mission ${i + 1}: options length ${raw.options?.length}`);
    if (!raw.title || !raw.question || !raw.explanation || !raw.briefing?.length) fail(`mission ${i + 1}: empty field`);
    console.log(`M${String(i + 1).padStart(2, '0')} ${mt.title}`);
    for (const T of [1, 0.5]) {
      const ctx = buildCtx(d.labels, T, base);
      m.stages.forEach((st, s) => {
        const v = st(ctx);
        const cap = fill(mt.stages[s], v.vars);
        if (/\{\w+\}/.test(cap)) fail(`M${i + 1} S${s + 1}: unfilled placeholder: ${cap}`);
        const titles = [v.tele.heatmap?.title, v.tele.topk?.title].filter(Boolean) as string[];
        for (const t of titles) if (/\{\w+\}/.test(t)) fail(`M${i + 1} S${s + 1}: unfilled label ${t}`);
        if (v.scene.rows.length !== v.scene.labels.length) fail(`M${i + 1} S${s + 1}: rows/labels mismatch`);
        if (v.scene.rows.flat().some((x) => !Number.isFinite(x))) fail(`M${i + 1} S${s + 1}: non-finite bar`);
        if (T === 1) console.log(`   S${s + 1}: ${cap}`);
      });
    }
    console.log(`   Q: ${mt.question}  ✓ ${mt.options[m.answer]}`);
  });
}

// ---- read-aloud: everything the speaker buttons read must come out speakable ----
const RISKY: [RegExp, string][] = [
  [/\d(?:\.\d+)?e[+-]?\d/i, 'scientific notation'],
  [/\//, 'slash'],
  [/[×√∞≈ᵀ²¹⁰]/, 'symbol'],
  [/Qwen/, '"Qwen" (should be said "Kun")'],
];
let speechIssues = 0;
// Sentence splitting must keep decimals whole.
for (const [txt, n] of [['31.6% and 2.1 and 0.0e+0', 1], ['It is 0.665. Next sentence.', 2], ['第 1 层。0.52。', 2]] as [string, number][]) {
  const got = chunks(txt).length;
  if (got !== n) {
    speechIssues++;
    console.error(`  ✗ chunks(${JSON.stringify(txt)}) gave ${got} parts, expected ${n}`);
  }
}
for (const lang of ['en', 'zh', 'ja'] as const) {
  const d = resolveDict(lang);
  const texts: string[] = [];
  MISSIONS.forEach((m, i) => {
    const mt = d.missions[i];
    const ctx = buildCtx(d.labels, 1, base);
    texts.push(mt.title, ...mt.briefing, mt.question, ...mt.options, mt.explanation);
    m.stages.forEach((st, si) => texts.push(fill(mt.stages[si], st(ctx).vars)));
  });
  texts.push(...d.lab.briefing, ...d.lab.stages.map((x) => x.caption));
  for (const t of texts) {
    const parts = chunks(speakable(t, lang));
    for (const part of parts) {
      for (const [re, why] of RISKY) {
        if (re.test(part)) {
          speechIssues++;
          console.error(`  ✗ speech ${lang}: ${why}: ${part}`);
        }
      }
      // Chinese numbers must be spelled out (digits may remain inside names like c2, L24, 0.5B).
      if (lang === 'zh' && /(?<![A-Za-z\d.])\d+(?![A-Za-z\d]|\.\d)/.test(part.replace(/\{\w+\}/g, ''))) {
        speechIssues++;
        console.error(`  ✗ speech zh: digits left: ${part}`);
      }
    }
  }
}
problems += speechIssues;
console.log(speechIssues ? `${speechIssues} read-aloud issue(s)` : 'Read-aloud text OK in en / zh / ja');

console.log(problems ? `\n${problems} problem(s)` : '\nAll missions OK in en / zh / ja');
process.exit(problems ? 1 : 0);
