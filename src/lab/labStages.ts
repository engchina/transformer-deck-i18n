// Stage builders for the real-model lab. Same output shape as the missions (scene + telemetry +
// caption variables), but fed by real Qwen2.5-0.5B traces computed in the browser.

import type { LabText, LabelText } from '../i18n/types';
import { fill } from '../i18n/fill';
import type { StageView, TopkSpec } from '../missions/missions';
import { QCFG, type QwenTrace } from '../qwen/config';
import type { SceneSpec } from '../scene/types';

export const LAB_PROMPT = 'The capital of France is';
export const LAB_BANK_A = 'I sat on the river bank';
export const LAB_BANK_B = 'I put money in my bank';
export const PARIS_ID = 12095;
const CH = 48; // channels drawn as bars
const HM_CH = 24; // channels in the heatmap
const { d, layers: NL, heads, kvHeads } = QCFG;

export interface LabCtx {
  lab: LabText;
  labels: LabelText;
  main?: QwenTrace;
  gpu?: QwenTrace;
  cpu?: QwenTrace;
  bank?: [QwenTrace, QwenTrace];
  layer: number; // 0..24 (0 = after the lookup)
  head: number; // 1..14
  T: number; // temperature
}

export type LabNeed = 'model' | 'run' | 'bank' | 'both';
export type LabView = StageView | { need: LabNeed };

export const LAB_STAGES = 8;
/** Which stages use the layer / head sliders. */
export const stageUses = (s: number) => ({ layer: s === 1 || s === 2, head: s === 2 });

// ---------- helpers ----------

export const tokLabel = (s: string) => s.replace(/ /g, '␣').replace(/\n/g, '⏎').replace(/\t/g, '⇥') || '∅';
const word = (s: string) => s.trim() || tokLabel(s);
const f = (v: number, n = 2) => v.toFixed(n);
const pct = (v: number) => (v >= 0.001 ? `${(v * 100).toFixed(1)}%` : `${Number((v * 100).toPrecision(2))}%`);
const chLabels = (n: number) => Array.from({ length: n }, (_, i) => `c${i}`);

function rowsOf(a: Float32Array, T: number, width: number, cols: number): number[][] {
  return Array.from({ length: T }, (_, t) => Array.from(a.subarray(t * width, t * width + cols)));
}

function rms(a: Float32Array, t: number, width = d): number {
  let s = 0;
  for (let i = 0; i < width; i++) s += a[t * width + i] ** 2;
  return Math.sqrt(s / width);
}

function hiddenAt(tr: QwenTrace, l: number): Float32Array {
  return l === 0 ? tr.x0 : tr.layers[l - 1].afterFfn;
}

/** Qwen's hidden states have a few huge outlier channels: scale by the 98th percentile and clip. */
function robust(rows: number[][]): { rows: number[][]; scale: number } {
  const abs = rows.flat().map(Math.abs).sort((a, b) => a - b);
  const p = abs[Math.floor(abs.length * 0.98)] || 1;
  const lim = p * 1.6;
  return { rows: rows.map((r) => r.map((v) => Math.max(-lim, Math.min(lim, v)))), scale: 2.6 / p };
}

function streamScene(tr: QwenTrace, a: Float32Array, extra: Partial<SceneSpec> = {}): SceneSpec {
  const r = robust(rowsOf(a, tr.T, d, CH));
  return { layout: `qstream-${tr.T}x${CH}`, rows: r.rows, labels: tr.tokens.map(tokLabel), scale: r.scale, ...extra };
}

function lastLogits(tr: QwenTrace): Float32Array {
  const V = tr.logits.length / tr.T;
  return tr.logits.subarray((tr.T - 1) * V, tr.T * V);
}

function softmaxStats(logits: Float32Array, T: number): { max: number; sum: number } {
  let max = -Infinity;
  for (let i = 0; i < logits.length; i++) if (logits[i] > max) max = logits[i];
  let sum = 0;
  for (let i = 0; i < logits.length; i++) sum += Math.exp((logits[i] - max) / T);
  return { max, sum };
}

function cos(a: Float32Array, ia: number, b: Float32Array, ib: number): number {
  let ab = 0;
  let aa = 0;
  let bb = 0;
  for (let i = 0; i < d; i++) {
    const x = a[ia * d + i];
    const y = b[ib * d + i];
    ab += x * y;
    aa += x * x;
    bb += y * y;
  }
  return ab / Math.sqrt(aa * bb);
}

function bankPos(tr: QwenTrace): number {
  for (let i = tr.tokens.length - 1; i >= 0; i--) if (/bank/i.test(tr.tokens[i])) return i;
  return tr.T - 1;
}

// ---------- stages ----------

export function buildLab(stage: number, c: LabCtx): LabView {
  const tr = c.main;
  const lab = c.lab;
  switch (stage) {
    case 0: {
      if (!tr) return { need: 'run' };
      return {
        scene: streamScene(tr, tr.x0),
        tele: {
          shape: { name: 'input_ids', dims: [1, tr.T] },
          code: `tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")\ntok(${JSON.stringify(tr.prompt)}).input_ids\n# -> [[${tr.ids.join(', ')}]]`,
          topk: { title: lab.topIds, items: tr.tokens.map((t, i) => ({ label: tokLabel(t), value: `#${tr.ids[i]}`, bar: 1 })) },
        },
        vars: { prompt: tr.prompt, n: tr.T, ids: `[${tr.ids.join(', ')}]`, vocab: tr.tokenizerSize.toLocaleString('en-US') },
      };
    }
    case 1: {
      if (!tr) return { need: 'run' };
      const L = c.layer;
      const h = hiddenAt(tr, L);
      const r = Array.from({ length: tr.T }, (_, t) => rms(h, t));
      return {
        scene: streamScene(tr, h),
        tele: {
          shape: { name: L === 0 ? 'embeds' : `hidden_states[${L}]`, dims: [1, tr.T, d] },
          code: `out = model(**inputs, output_hidden_states=True)\nh = out.hidden_states[${L}]   # [1, ${tr.T}, ${d}]\n# ${fill(lab.channels, { ch: CH, d })}`,
          heatmap: {
            title: fill(lab.hmStream, { l: L }),
            m: rowsOf(h, tr.T, d, HM_CH),
            rows: tr.tokens.map(tokLabel),
            cols: chLabels(HM_CH),
            kind: 'signed',
          },
        },
        vars: { L, NL, T: tr.T, d, rms: f(r.reduce((a, b) => a + b, 0) / r.length) },
      };
    }
    case 2: {
      if (!tr) return { need: 'run' };
      const L = Math.max(1, c.layer);
      const H = c.head;
      const lay = tr.layers[L - 1];
      const T = tr.T;
      const m = Array.from({ length: T }, (_, i) =>
        Array.from(lay.probs.subarray(((H - 1) * T + i) * T, ((H - 1) * T + i + 1) * T)),
      );
      const last = m[T - 1];
      let top = 0;
      last.forEach((v, j) => {
        if (v > last[top]) top = j;
      });
      const kv = Math.floor((H - 1) / (heads / kvHeads)) + 1;
      return {
        scene: streamScene(tr, lay.attnIn, { arcs: m }),
        tele: {
          shape: { name: 'attentions', dims: [1, heads, T, T] },
          code: `out = model(**inputs, output_attentions=True)\nout.attentions[${L - 1}][0, ${H - 1}]   # [${T}, ${T}]\n# ${heads} query heads, ${kvHeads} k/v heads (GQA): head ${H} reads k/v head ${kv}`,
          heatmap: {
            title: fill(lab.hmProbs, { l: L, h: H }),
            m,
            rows: tr.tokens.map(tokLabel),
            cols: tr.tokens.map(tokLabel),
            kind: 'prob',
          },
        },
        vars: { L, H, heads, kv, share: heads / kvHeads - 1, last: word(tr.tokens[T - 1]), top: word(tr.tokens[top]), w: f(last[top]) },
      };
    }
    case 3: {
      if (!tr) return { need: 'run' };
      const T = tr.T;
      const grid = Array.from({ length: NL + 1 }, (_, l) => Array.from({ length: T }, (_, t) => rms(hiddenAt(tr, l), t)));
      let best = { v: 0, l: 0, t: 0 };
      grid.forEach((row, l) =>
        row.forEach((v, t) => {
          if (v > best.v) best = { v, l, t };
        }),
      );
      const finals = grid[NL].filter((_, t) => t !== best.t);
      return {
        scene: {
          layout: `qrms-${NL + 1}x${T}`,
          rows: grid,
          labels: grid.map((_, l) => `L${l}`),
          scale: 3.2 / best.v,
          glow: [best.l],
          positiveOnly: true,
        },
        tele: {
          shape: { name: 'rms', dims: [NL + 1, T] },
          code: `for l, h in enumerate(out.hidden_states):\n    print(l, h[0].pow(2).mean(-1).sqrt())   # one value per token`,
          heatmap: {
            title: lab.hmRms,
            m: tr.tokens.map((_, t) => grid.map((row) => row[t])),
            rows: tr.tokens.map(tokLabel),
            cols: grid.map((_, l) => `${l}`),
            kind: 'signed',
          },
        },
        vars: {
          NL,
          maxTok: word(tr.tokens[best.t]),
          maxVal: f(best.v, 1),
          maxLayer: best.l,
          lo: finals.length ? f(Math.min(...finals), 1) : '—',
          hi: finals.length ? f(Math.max(...finals), 1) : '—',
        },
      };
    }
    case 4: {
      if (!tr) return { need: 'run' };
      const lay = tr.layers[0];
      const [c0, c1] = tr.ffnCheck;
      return {
        scene: streamScene(tr, lay.ffnOut, { glow: [tr.T - 1] }),
        tele: {
          shape: { name: 'mlp_out', dims: [1, tr.T, d] },
          code: `mlp = model.model.layers[0].mlp          # SwiGLU ${d} -> ${QCFG.ffn} -> ${d}\nbatch = mlp(x)                          # all ${tr.T} rows\nalone = mlp(x[:, -1:])                  # last row only\n(alone[0, 0] - batch[0, -1]).abs().max()   # ${c0.maxDiff.toExponential(1)}`,
          topk: {
            title: lab.ffnTitle,
            items: tr.ffnCheck.map((x) => ({ label: `L${x.layer + 1} · ${tokLabel(tr.tokens[x.row])}`, value: x.maxDiff.toExponential(1), bar: 0 })),
          },
        },
        vars: { d0: c0.maxDiff.toExponential(1), d24: c1.maxDiff.toExponential(1), NL },
      };
    }
    case 5: {
      if (!tr) return { need: 'run' };
      const last = lastLogits(tr);
      const { max, sum } = softmaxStats(last, c.T);
      const p = (logit: number) => Math.exp((logit - max) / c.T) / sum;
      const top = tr.top.slice(0, 12);
      const probs = top.map((x) => p(x.logit));
      const topk: TopkSpec = {
        title: fill(lab.topNext, { T: c.T.toFixed(2) }),
        items: top.slice(0, 8).map((x, i) => ({ label: tokLabel(x.text), value: pct(probs[i]), bar: probs[i] / probs[0], hot: i === 0 })),
      };
      const isDefault = tr.prompt === LAB_PROMPT && Math.abs(c.T - 1) < 1e-9;
      return {
        scene: { layout: 'qnext', rows: probs.map((v) => [v]), labels: top.map((x) => tokLabel(x.text)), scale: 4, glow: [0], positiveOnly: true },
        tele: {
          shape: { name: 'logits[0, -1]', dims: [QCFG.vocab] },
          code: `logits = out.logits[0, -1]               # [${QCFG.vocab}]\nprobs = softmax(logits / ${c.T.toFixed(2)})\n# top: ${JSON.stringify(top[0].text)}  logit ${top[0].logit.toFixed(3)}`,
          topk,
          temperature: true,
        },
        vars: {
          prompt: tr.prompt,
          top: word(top[0].text),
          p: pct(probs[0]),
          T: c.T.toFixed(2),
          ref: isDefault ? fill(lab.refParis, { p: pct(p(last[PARIS_ID])) }) : '',
        },
      };
    }
    case 6: {
      if (!c.bank) return { need: 'bank' };
      const [A, B] = c.bank;
      const ia = bankPos(A);
      const ib = bankPos(B);
      const cs = Array.from({ length: NL + 1 }, (_, l) => cos(hiddenAt(A, l), ia, hiddenAt(B, l), ib));
      return {
        scene: { layout: 'qcos', rows: cs.map((v) => [v]), labels: cs.map((_, l) => `L${l}`), scale: 3, glow: [0, 12, NL] },
        tele: {
          shape: { name: 'cos', dims: [NL + 1] },
          code: `a = model(**tok(${JSON.stringify(A.prompt)}, return_tensors="pt"), output_hidden_states=True)\nb = model(**tok(${JSON.stringify(B.prompt)}, return_tensors="pt"), output_hidden_states=True)\ncos(a.hidden_states[l][0, ${ia}], b.hidden_states[l][0, ${ib}])`,
          topk: {
            title: lab.cosTitle,
            items: [0, 6, 12, 18, NL].map((l) => ({ label: `L${l}`, value: cs[l].toFixed(3), bar: Math.max(0, cs[l]), hot: l === 0 || l === NL })),
          },
        },
        vars: { a: A.prompt, b: B.prompt, c0: cs[0].toFixed(3), c12: cs[12].toFixed(3), c24: cs[NL].toFixed(3), NL },
      };
    }
    case 7: {
      if (!c.gpu || !c.cpu || c.gpu.prompt !== c.cpu.prompt) return { need: 'both' };
      const g = lastLogits(c.gpu);
      const cl = lastLogits(c.cpu);
      let diff = 0;
      for (let i = 0; i < c.gpu.logits.length; i++) diff = Math.max(diff, Math.abs(c.gpu.logits[i] - c.cpu.logits[i]));
      const top = c.gpu.top.slice(0, 8);
      return {
        scene: {
          layout: 'qcmp',
          rows: top.map((x) => [g[x.id], cl[x.id]]),
          labels: top.map((x) => tokLabel(x.text)),
          scale: 3 / Math.max(...top.map((x) => Math.abs(g[x.id]))),
        },
        tele: {
          shape: { name: 'logits', dims: [1, c.gpu.T, QCFG.vocab] },
          code: `# z = 0: GPU (WebGPU, float32 sums in the shader)\n# z = 1: CPU (Web Worker, float64 sums in JS)\n(gpu.logits - cpu.logits).abs().max()   # ${diff.toExponential(2)}`,
          topk: {
            title: lab.cmpTitle,
            items: top.map((x, i) => ({
              label: tokLabel(x.text),
              value: `${g[x.id].toFixed(3)} / ${cl[x.id].toFixed(3)}`,
              bar: g[x.id] / g[top[0].id],
              hot: i === 0,
            })),
          },
        },
        vars: {
          gms: Math.round(c.gpu.ms),
          cms: Math.round(c.cpu.ms),
          diff: diff.toExponential(2),
          same: c.gpu.top[0].id === c.cpu.top[0].id ? lab.yes : lab.no,
        },
      };
    }
  }
  return { need: 'run' };
}
