// Mission logic: which tensors each stage shows and which numbers fill the captions.
// All human-readable text lives in the i18n dictionaries; this file only computes.

import type { LabelText } from '../i18n/types';
import { fill } from '../i18n/fill';
import { argmax, cosine, frobenius, maxAbs, softmax, type Mat, type Vec } from '../model/math';
import { CONFIG, QWEN, VOCAB, ffn, forward, initWeights, type Trace, type Weights } from '../model/model';
import type { SceneSpec } from '../scene/types';

export interface HeatmapSpec {
  title: string;
  m: Mat;
  rows: string[];
  cols: string[];
  kind: 'signed' | 'prob';
}

export interface TopkSpec {
  title: string;
  items: { label: string; value: string; bar: number; hot?: boolean }[];
}

export interface Telemetry {
  shape?: { name: string; dims: (number | string)[] };
  code?: string;
  heatmap?: HeatmapSpec;
  topk?: TopkSpec;
  temperature?: boolean;
  /** Numbers come from a real Qwen2.5-0.5B run reported by the source deck, not from the toy. */
  realRun?: boolean;
}

export interface StageView {
  scene: SceneSpec;
  tele: Telemetry;
  vars: Record<string, string | number>;
}

export interface Ctx {
  w: Weights;
  P: Trace; // "The capital of France is"
  U: Trace; // prompt with an unknown word
  A: Trace; // "i sat on the river bank"
  B: Trace; // "i put money in my bank"
  streamScale: number;
  T: number; // temperature
  lab: LabelText;
}

export interface MissionDef {
  id: string;
  tag: string;
  answer: 0 | 1 | 2 | 3;
  stages: ((c: Ctx) => StageView)[];
}

export const PROMPT = 'The capital of France is';
export const PROMPT_UNK = 'The capital of Japan is';
export const BANK_A = 'i sat on the river bank';
export const BANK_B = 'i put money in my bank';

/**
 * Real Qwen2.5-0.5B numbers for the prompt "The capital of France is", as reported by the source
 * deck (bingbuilds.com/AttentionBasedTransformer). They are shown as data, not computed here.
 */
export const QWEN_RUN = {
  ids: [785, 6722, 315, 9625, 374],
  // label, logit, probability over the full 151,936-token vocabulary
  top: [
    ["' Paris'", 17.843, 0.315588],
    ["' London'", 12.014, 0.000928],
    ["' Tokyo'", 8.25, 0.0000215],
    ["' cheese'", 3.3, 0.00000015],
  ] as [string, number, number][],
  bankCos24: 0.806,
};
const QWEN_REST = 1 - QWEN_RUN.top.reduce((s, r) => s + r[2], 0);
const QWEN_REST_N = QWEN.vocab - QWEN_RUN.top.length;

export function buildCtx(lab: LabelText, T: number, base?: Omit<Ctx, 'lab' | 'T'>): Ctx {
  return { ...(base ?? buildBase()), lab, T };
}

export function buildBase(): Omit<Ctx, 'lab' | 'T'> {
  const w = initWeights();
  const P = forward(w, PROMPT);
  const mats: Mat[] = [P.x0, P.finalNorm];
  for (const L of P.layers) mats.push(L.attnIn, L.attnOut, L.afterAttn, L.ffnIn, L.ffnOut, L.afterFfn);
  const streamScale = 2.6 / Math.max(...mats.map(maxAbs));
  return { w, P, U: forward(w, PROMPT_UNK), A: forward(w, BANK_A), B: forward(w, BANK_B), streamScale };
}

// ---------- formatting helpers ----------

const f = (v: number, d = 2) => (Number.isFinite(v) ? v.toFixed(d) : v > 0 ? '∞' : '−∞');
const pct = (v: number, d = 1) => `${(v * 100).toFixed(d)}%`;
/** Percent that stays readable for tiny values: 31.6%, 0.093%, 0.0022%. */
const pctSmart = (v: number) => (v >= 0.01 ? pct(v) : `${Number((v * 100).toPrecision(2))}%`);
const shapeStr = (m: Mat) => `${m.length} × ${m[0].length}`;
const vocabLabels = [...VOCAB];
const channelLabels = Array.from({ length: CONFIG.d }, (_, i) => `c${i}`);

function topk(values: Vec, labels: string[], k: number, fmt: (v: number) => string, title: string, hot?: number): TopkSpec {
  const mx = Math.max(...values.map(Math.abs)) || 1;
  const idx = values.map((_, i) => i).sort((a, b) => values[b] - values[a]).slice(0, k);
  return {
    title,
    items: idx.map((i) => ({ label: labels[i], value: fmt(values[i]), bar: Math.abs(values[i]) / mx, hot: i === hot })),
  };
}

// ---------- scene helpers ----------

function stream(c: Ctx, m: Mat, labels: string[], extra: Partial<SceneSpec> = {}): SceneSpec {
  return { layout: `stream-${m.length}x${m[0].length}`, rows: m, labels, scale: c.streamScale, ...extra };
}

function vocabRow(values: Vec, scale: number, extra: Partial<SceneSpec> = {}): SceneSpec {
  return { layout: 'vocab', rows: values.map((v) => [v]), labels: vocabLabels, scale, ...extra };
}

function embedTable(c: Ctx, glow: number[]): SceneSpec {
  return { layout: 'embed', rows: c.w.embed, labels: vocabLabels, scale: 2.2 / maxAbs(c.w.embed), glow };
}

/** The real Qwen run: four measured tokens plus one bar for everything else. */
function qwenRealScene(c: Ctx): SceneSpec {
  const rows = [...QWEN_RUN.top.map((r) => [r[2]]), [QWEN_REST]];
  const labels = [...QWEN_RUN.top.map((r) => r[0]), fill(c.lab.otherTokens, { n: QWEN_REST_N.toLocaleString('en-US') })];
  return { layout: 'qwen-real', rows, labels, scale: 4, glow: [0], positiveOnly: true };
}

function qwenRealTopk(c: Ctx): TopkSpec {
  const items = QWEN_RUN.top.map((r, i) => ({ label: r[0], value: pctSmart(r[2]), bar: r[2] / QWEN_REST, hot: i === 0 }));
  items.push({ label: fill(c.lab.otherTokens, { n: QWEN_REST_N.toLocaleString('en-US') }), value: pctSmart(QWEN_REST), bar: 1, hot: false });
  return { title: c.lab.topkReal, items };
}

function hits(ids: number[]): Vec {
  return VOCAB.map((_, i) => (ids.includes(i) ? 1 : 0.04));
}

const heat = (title: string, m: Mat, rows: string[], cols: string[], kind: 'signed' | 'prob' = 'signed'): HeatmapSpec => ({
  title, m, rows, cols, kind,
});

// ---------- missions ----------

export const MISSIONS: MissionDef[] = [
  // 1. Which token comes next?
  {
    id: 'next-token',
    tag: 'NEXT',
    answer: 1,
    stages: [
      (c) => ({
        scene: qwenRealScene(c),
        tele: {
          shape: { name: 'probs', dims: [QWEN.vocab] },
          code: `# real Qwen2.5-0.5B\nlogits = model(**inputs).logits   # [1, 5, ${QWEN.vocab}]\nprobs = softmax(logits[0, -1])    # [${QWEN.vocab}]\n# ' Paris': logit ${QWEN_RUN.top[0][1]} -> p ${QWEN_RUN.top[0][2]}`,
          topk: qwenRealTopk(c),
          realRun: true,
        },
        vars: {
          prompt: PROMPT,
          qv: QWEN.vocab.toLocaleString('en-US'),
          pParis: pctSmart(QWEN_RUN.top[0][2]),
          pLondon: pctSmart(QWEN_RUN.top[1][2]),
          pRest: pctSmart(QWEN_REST),
          nRest: QWEN_REST_N.toLocaleString('en-US'),
        },
      }),
      (c) => {
        const top = argmax(c.P.probs);
        return {
          scene: vocabRow(c.P.probs, 4, { glow: [top], positiveOnly: true }),
          tele: {
            shape: { name: 'probs', dims: [CONFIG.vocab] },
            code: `probs = softmax(toy_model(ids)[-1])\n# untrained weights, seed ${CONFIG.seed}`,
            topk: topk(c.P.probs, vocabLabels, 6, pct, c.lab.topkToy, top),
          },
          vars: { top: VOCAB[top], pTop: pct(c.P.probs[top]), pParis: pct(c.P.probs[VOCAB.indexOf('paris')], 2) },
        };
      },
      (c) => ({
        scene: qwenRealScene(c),
        tele: {
          code: `ids = tok.encode(prompt)\nfor _ in range(max_new_tokens):\n    probs = softmax(model(ids)[-1])\n    ids.append(probs.argmax())   # one pass -> one token`,
          topk: qwenRealTopk(c),
          realRun: true,
        },
        vars: {},
      }),
    ],
  },

  // 2. Text -> token IDs
  {
    id: 'tokens',
    tag: 'TOKENS',
    answer: 2,
    stages: [
      (c) => ({
        scene: vocabRow(hits(c.P.ids), 2.2, { glow: c.P.ids, positiveOnly: true }),
        tele: {
          shape: { name: 'ids', dims: [c.P.ids.length] },
          code: `ids = tok.encode("${PROMPT}")\n# -> [${c.P.ids.join(', ')}]`,
          topk: { title: c.lab.tokenIds, items: c.P.tokens.map((t, i) => ({ label: t, value: `#${c.P.ids[i]}`, bar: 1 })) },
        },
        vars: { text: PROMPT, n: c.P.ids.length, ids: `[${c.P.ids.join(', ')}]`, V: CONFIG.vocab },
      }),
      (c) => ({
        scene: vocabRow(hits(c.U.ids), 2.2, { glow: c.U.ids, positiveOnly: true }),
        tele: {
          shape: { name: 'ids', dims: [c.U.ids.length] },
          code: `ids = tok.encode("${PROMPT_UNK}")\n# -> [${c.U.ids.join(', ')}]   # 'japan' is not in the vocabulary`,
          topk: { title: c.lab.tokenIds, items: c.U.tokens.map((t, i) => ({ label: t, value: `#${c.U.ids[i]}`, bar: 1, hot: c.U.ids[i] === 0 })) },
        },
        vars: { unkText: PROMPT_UNK, unkIds: `[${c.U.ids.join(', ')}]` },
      }),
      (c) => ({
        scene: vocabRow(hits(c.P.ids), 2.2, { glow: c.P.ids, positiveOnly: true }),
        tele: {
          shape: { name: 'vocab_size', dims: [QWEN.vocab] },
          code: `# Qwen2.5: byte-level BPE, sub-word tokens\ntok.vocab_size            # ${QWEN.vocab}\ntok("${PROMPT}").input_ids\n# -> [[${QWEN_RUN.ids.join(', ')}]]\ntok.tokenize(" Paris")     # ['ĠParis']  (Ġ = leading space)\ntok.tokenize("Paris")      # ['Paris']   (a different ID)`,
        },
        vars: { qv: QWEN.vocab.toLocaleString('en-US'), V: CONFIG.vocab, qids: `[${QWEN_RUN.ids.join(', ')}]` },
      }),
    ],
  },

  // 3. The embedding table is a lookup
  {
    id: 'embedding',
    tag: 'EMBED',
    answer: 0,
    stages: [
      (c) => ({
        scene: embedTable(c, c.P.ids),
        tele: {
          shape: { name: 'embed', dims: [CONFIG.vocab, CONFIG.d] },
          code: `embed = nn.Embedding(${CONFIG.vocab}, ${CONFIG.d})   # one row per token`,
          heatmap: heat(c.lab.embedTable, c.w.embed, vocabLabels, channelLabels),
        },
        vars: { V: CONFIG.vocab, d: CONFIG.d, ids: `[${c.P.ids.join(', ')}]` },
      }),
      (c) => ({
        scene: stream(c, c.P.x0, c.P.tokens),
        tele: {
          shape: { name: 'h0', dims: [c.P.x0.length, CONFIG.d] },
          code: `h0 = embed.weight[ids]    # [${c.P.x0.length}, ${CONFIG.d}]  just row copies`,
          heatmap: heat('h0', c.P.x0, c.P.tokens, channelLabels),
        },
        vars: { n: c.P.x0.length, shape: shapeStr(c.P.x0) },
      }),
      (c) => {
        const pid = VOCAB.indexOf('paris');
        const row = c.w.embed[pid];
        return {
          scene: embedTable(c, [pid]),
          tele: {
            shape: { name: 'embed[6]', dims: [CONFIG.d] },
            code: `embed.weight[${pid}]   # 'paris'\n# [${row.map((v) => f(v)).join(', ')}]`,
            heatmap: heat(`embed[${pid}]`, [row], ['paris'], channelLabels),
          },
          vars: { pid, row: row.map((v) => f(v)).join(', '), d: CONFIG.d },
        };
      },
    ],
  },

  // 4. hidden_size is the width of the stream
  {
    id: 'hidden-size',
    tag: 'WIDTH',
    answer: 3,
    stages: [
      (c) => ({
        scene: stream(c, c.P.x0, c.P.tokens),
        tele: {
          shape: { name: 'h0', dims: [c.P.x0.length, CONFIG.d] },
          code: `config.hidden_size   # ${CONFIG.d} (toy)  /  ${QWEN.d} (Qwen2.5-0.5B)`,
          heatmap: heat('h0', c.P.x0, c.P.tokens, channelLabels),
        },
        vars: { n: c.P.x0.length, d: CONFIG.d, shape: shapeStr(c.P.x0) },
      }),
      (c) => {
        const m = c.P.layers[0].afterFfn;
        return {
          scene: stream(c, m, c.P.tokens),
          tele: {
            shape: { name: 'h1', dims: [m.length, m[0].length] },
            code: `h1 = layer_1(h0)   # [${m.length}, ${m[0].length}]  same width`,
            heatmap: heat('h1', m, c.P.tokens, channelLabels),
          },
          vars: { shape: shapeStr(m) },
        };
      },
      (c) => {
        const m = c.P.layers[1].afterFfn;
        return {
          scene: stream(c, m, c.P.tokens),
          tele: {
            shape: { name: 'h2', dims: [m.length, m[0].length] },
            code: `# Qwen2.5-0.5B\nhidden_size        = ${QWEN.d}\nnum_hidden_layers  = ${QWEN.layers}\nintermediate_size  = ${QWEN.ffn}   # only inside the FFN`,
            heatmap: heat('h2', m, c.P.tokens, channelLabels),
          },
          vars: { shape: shapeStr(m), qd: QWEN.d, ql: QWEN.layers, qf: QWEN.ffn },
        };
      },
    ],
  },

  // 5. Same word, same vector — until context
  {
    id: 'context',
    tag: 'CONTEXT',
    answer: 1,
    stages: [0, 1, 2].map((depth) => (c: Ctx): StageView => {
      const pick = (t: Trace) => (depth === 0 ? t.x0 : t.layers[depth - 1].afterFfn)[5];
      const a = pick(c.A);
      const b = pick(c.B);
      const cosAt = (dd: number) => {
        const p = (t: Trace) => (dd === 0 ? t.x0 : t.layers[dd - 1].afterFfn)[5];
        return cosine(p(c.A), p(c.B));
      };
      const cs = [0, 1, 2].map(cosAt);
      const names = [c.lab.lookup, fill(c.lab.afterLayer, { n: 1 }), fill(c.lab.afterLayer, { n: 2 })];
      return {
        scene: { layout: 'bank', rows: [a, b], labels: [c.lab.bankRiver, c.lab.bankMoney], scale: c.streamScale },
        tele: {
          shape: { name: 'bank', dims: [2, CONFIG.d] },
          code: `a = model.trace("${BANK_A}")\nb = model.trace("${BANK_B}")\ncos(a[${depth === 0 ? 'h0' : `h${depth}`}][5], b[${depth === 0 ? 'h0' : `h${depth}`}][5])   # ${cs[depth].toFixed(3)}`,
          heatmap: heat(names[depth], [a, b], [c.lab.bankRiver, c.lab.bankMoney], channelLabels),
          topk: {
            title: c.lab.cosine,
            items: cs.map((v, i) => ({ label: names[i], value: v.toFixed(3), bar: Math.max(0, v), hot: i === depth })),
          },
        },
        vars: {
          a: BANK_A, b: BANK_B, cos0: cs[0].toFixed(3), cos1: cs[1].toFixed(3), cos2: cs[2].toFixed(3),
          qcos: QWEN_RUN.bankCos24.toFixed(3), ql: QWEN.layers,
        },
      };
    }),
  },

  // 6. Attention: who reads whom
  {
    id: 'attention',
    tag: 'ATTN',
    answer: 0,
    stages: [
      (c) => {
        const L = c.P.layers[0];
        return {
          scene: stream(c, L.attnIn, c.P.tokens),
          tele: {
            shape: { name: 'q', dims: [L.q.length, CONFIG.d] },
            code: `h = rms_norm(x)\nq, k, v = h @ Wq, h @ Wk, h @ Wv   # each [${L.q.length}, ${CONFIG.d}]\nq, k = rope(q), rope(k)           # base ${CONFIG.ropeBase}\n# split: ${CONFIG.heads} heads x ${CONFIG.headDim} dims\n\n# Qwen2.5-0.5B differs in three details:\n#   q/k/v projections add a bias (o_proj has none)\n#   ${QWEN.heads} query heads share ${QWEN.kvHeads} k/v heads (GQA)\n#   RoPE base 1,000,000`,
            heatmap: heat(c.lab.q, L.q, c.P.tokens, channelLabels),
          },
          vars: { shape: shapeStr(L.q), heads: CONFIG.heads, hd: CONFIG.headDim, qh: QWEN.heads, qkv: QWEN.kvHeads },
        };
      },
      (c) => {
        const L = c.P.layers[0];
        return {
          scene: stream(c, L.attnIn, c.P.tokens),
          tele: {
            shape: { name: 'scores', dims: [CONFIG.heads, c.P.tokens.length, c.P.tokens.length] },
            code: `scores = q_h @ k_h.T / sqrt(${CONFIG.headDim})`,
            heatmap: heat(fill(c.lab.scoresHead, { h: 1 }), L.heads[0].scores, c.P.tokens, c.P.tokens),
          },
          vars: { n: c.P.tokens.length, hd: CONFIG.headDim, sq: f(Math.sqrt(CONFIG.headDim), 0) },
        };
      },
      (c) => {
        const L = c.P.layers[0];
        const hidden = L.heads[0].masked.flat().filter((v) => !Number.isFinite(v)).length;
        return {
          scene: stream(c, L.attnIn, c.P.tokens),
          tele: {
            shape: { name: 'scores', dims: [CONFIG.heads, c.P.tokens.length, c.P.tokens.length] },
            code: `mask = j > i                     # the future\nscores = scores.masked_fill(mask, -inf)`,
            heatmap: heat(fill(c.lab.maskedHead, { h: 1 }), L.heads[0].masked, c.P.tokens, c.P.tokens),
          },
          vars: { hidden },
        };
      },
      (c) => {
        const L = c.P.layers[0];
        const p = L.heads[0].probs;
        const last = p[p.length - 1];
        const top = argmax(last);
        return {
          scene: stream(c, L.attnIn, c.P.tokens, { arcs: p }),
          tele: {
            shape: { name: 'probs', dims: [CONFIG.heads, p.length, p.length] },
            code: `probs = softmax(scores, dim=-1)   # each row sums to 1`,
            heatmap: heat(fill(c.lab.probsHead, { h: 1 }), p, c.P.tokens, c.P.tokens, 'prob'),
          },
          vars: {
            last: c.P.tokens[p.length - 1],
            topKey: c.P.tokens[top],
            w: f(last[top]),
            rowSum: last.reduce((s, v) => s + v, 0).toFixed(3),
          },
        };
      },
      (c) => {
        const L = c.P.layers[0];
        const p = L.heads[1].probs;
        return {
          scene: stream(c, L.attnOut, c.P.tokens, { arcs: p }),
          tele: {
            shape: { name: 'attn_out', dims: [L.attnOut.length, CONFIG.d] },
            code: `heads = [probs_h @ v_h for h in range(${CONFIG.heads})]   # each [${p.length}, ${CONFIG.headDim}]\nattn_out = concat(heads) @ Wo                    # [${p.length}, ${CONFIG.d}]`,
            heatmap: heat(fill(c.lab.probsHead, { h: 2 }), p, c.P.tokens, c.P.tokens, 'prob'),
          },
          vars: { shape: shapeStr(L.attnOut), heads: CONFIG.heads, hd: CONFIG.headDim },
        };
      },
    ],
  },

  // 7. The FFN thinks alone
  {
    id: 'ffn',
    tag: 'FFN',
    answer: 2,
    stages: [
      (c) => {
        const L = c.P.layers[0];
        return {
          scene: stream(c, L.ffnIn, c.P.tokens),
          tele: {
            shape: { name: 'ffn_in', dims: [L.ffnIn.length, CONFIG.d] },
            code: `def ffn(x):                       # toy: x is [rows, ${CONFIG.d}]\n    return relu(x @ W1) @ W2      # ${CONFIG.d} -> ${CONFIG.ffn} -> ${CONFIG.d}\n\ndef qwen_mlp(x):                  # Qwen2.5: SwiGLU\n    gate, up = x @ W_gate, x @ W_up    # ${QWEN.d} -> ${QWEN.ffn}, twice\n    return (silu(gate) * up) @ W_down  # ${QWEN.ffn} -> ${QWEN.d}`,
            heatmap: heat(c.lab.ffnIn, L.ffnIn, c.P.tokens, channelLabels),
          },
          vars: { d: CONFIG.d, ff: CONFIG.ffn, qd: QWEN.d, qf: QWEN.ffn },
        };
      },
      (c) => {
        const L = c.P.layers[0];
        const all = L.ffnHidden.flat();
        const zeros = all.filter((v) => v === 0).length / all.length;
        return {
          scene: {
            layout: `hidden-${L.ffnHidden.length}x${CONFIG.ffn}`,
            rows: L.ffnHidden,
            labels: c.P.tokens,
            scale: 2.6 / maxAbs(L.ffnHidden),
          },
          tele: {
            shape: { name: 'hidden', dims: [L.ffnHidden.length, CONFIG.ffn] },
            code: `hidden = relu(x @ W1)   # [${L.ffnHidden.length}, ${CONFIG.ffn}]`,
            heatmap: heat(c.lab.ffnHidden, L.ffnHidden, c.P.tokens, Array.from({ length: CONFIG.ffn }, (_, i) => `${i}`)),
          },
          vars: { n: L.ffnHidden.length, ff: CONFIG.ffn, zeroPct: pct(zeros, 0) },
        };
      },
      (c) => {
        const L = c.P.layers[0];
        const lw = c.w.layers[0];
        const diffs = L.ffnIn.map((row, i) => {
          const solo = ffn([row], lw).out[0];
          return Math.max(...solo.map((v, j) => Math.abs(v - L.ffnOut[i][j])));
        });
        const r = c.P.tokens.indexOf('france');
        const mx = Math.max(...diffs);
        return {
          scene: stream(c, L.ffnOut, c.P.tokens, { glow: [r] }),
          tele: {
            shape: { name: 'ffn_out', dims: [L.ffnOut.length, CONFIG.d] },
            code: `batch = ffn(x)            # all ${L.ffnOut.length} rows together\nalone = ffn(x[${r}:${r + 1}])     # just '${c.P.tokens[r]}'\n(alone - batch[${r}]).abs().max()   # ${mx.toExponential(1)}`,
            topk: {
              title: c.lab.rowDiff,
              items: diffs.map((d, i) => ({ label: c.P.tokens[i], value: d.toExponential(1), bar: 0, hot: i === r })),
            },
          },
          vars: { tok: c.P.tokens[r], diff: mx.toExponential(1) },
        };
      },
    ],
  },

  // 8. Nothing passes through a layer — it is added on
  {
    id: 'residual',
    tag: 'RESID',
    answer: 3,
    stages: [
      (c) => {
        const L = c.P.layers[0];
        return {
          scene: stream(c, L.input, c.P.tokens),
          tele: {
            shape: { name: 'x', dims: [L.input.length, CONFIG.d] },
            code: `x = h0                       # layer 1 input`,
            heatmap: heat('x', L.input, c.P.tokens, channelLabels),
          },
          vars: { nx: f(frobenius(L.input)) },
        };
      },
      (c) => {
        const L = c.P.layers[0];
        return {
          scene: stream(c, L.attnOut, c.P.tokens),
          tele: {
            shape: { name: 'attn(norm(x))', dims: [L.attnOut.length, CONFIG.d] },
            code: `delta = attn(rms_norm(x))    # a change, not a replacement`,
            heatmap: heat(c.lab.attnOut, L.attnOut, c.P.tokens, channelLabels),
          },
          vars: { na: f(frobenius(L.attnOut)), ratio: pct(frobenius(L.attnOut) / frobenius(L.input), 0) },
        };
      },
      (c) => {
        const L = c.P.layers[0];
        return {
          scene: stream(c, L.afterAttn, c.P.tokens),
          tele: {
            shape: { name: 'x', dims: [L.afterAttn.length, CONFIG.d] },
            code: `x = x + attn(rms_norm(x))`,
            heatmap: heat(c.lab.afterAttn, L.afterAttn, c.P.tokens, channelLabels),
          },
          vars: { cosKeep: f(avgRowCos(L.input, L.afterAttn), 3) },
        };
      },
      (c) => {
        const L = c.P.layers[0];
        return {
          scene: stream(c, L.afterFfn, c.P.tokens),
          tele: {
            shape: { name: 'x', dims: [L.afterFfn.length, CONFIG.d] },
            code: `x = x + attn(rms_norm(x))\nx = x + ffn(rms_norm(x))     # one full layer`,
            heatmap: heat(c.lab.afterFfn, L.afterFfn, c.P.tokens, channelLabels),
          },
          vars: { ratio2: pct(frobenius(L.ffnOut) / frobenius(L.afterAttn), 0), cosKeep2: f(avgRowCos(L.input, L.afterFfn), 3) },
        };
      },
    ],
  },

  // 9. Logits -> softmax
  {
    id: 'softmax',
    tag: 'SOFTMAX',
    answer: 0,
    stages: [
      (c) => ({
        scene: stream(c, c.P.finalNorm, c.P.tokens),
        tele: {
          shape: { name: 'logits', dims: [c.P.logits.length, CONFIG.vocab] },
          code: `h = rms_norm(x)               # final norm\nlogits = h @ embed.weight.T   # tied head: [${c.P.logits.length}, ${CONFIG.vocab}]\n# real Qwen keeps a batch axis: outputs.logits is [1, 5, ${QWEN.vocab}]`,
          heatmap: heat(c.lab.logits, c.P.logits, c.P.tokens, vocabLabels),
        },
        vars: { n: c.P.logits.length, V: CONFIG.vocab, d: CONFIG.d },
      }),
      (c) => {
        const row = c.P.logits[c.P.logits.length - 1];
        const top = argmax(row);
        return {
          scene: vocabRow(row, 2.6 / maxAbs([row]), { glow: [top] }),
          tele: {
            shape: { name: 'logits[-1]', dims: [CONFIG.vocab] },
            code: `last = logits[-1]   # only the last position predicts the next token`,
            topk: topk(row, vocabLabels, 6, (v) => f(v), c.lab.logitsLast, top),
          },
          vars: { top: VOCAB[top], topLogit: f(row[top]), min: f(Math.min(...row)) },
        };
      },
      (c) => {
        const row = c.P.logits[c.P.logits.length - 1];
        const p = softmax(row, c.T);
        const top = argmax(p);
        return {
          scene: vocabRow(p, 4, { glow: [top], positiveOnly: true }),
          tele: {
            shape: { name: 'probs', dims: [CONFIG.vocab] },
            code: `probs = softmax(last / T)   # T = ${c.T.toFixed(2)}`,
            topk: topk(p, vocabLabels, 6, pct, fill(c.lab.probsAtT, { T: c.T.toFixed(2) }), top),
            temperature: true,
          },
          vars: { T: c.T.toFixed(2), top: VOCAB[top], pTop: pct(p[top]) },
        };
      },
    ],
  },

  // 10. Two jobs, twenty-four times
  {
    id: 'pipeline',
    tag: 'STACK',
    answer: 2,
    stages: [
      (c) => ({
        scene: stream(c, c.P.x0, c.P.tokens),
        tele: {
          shape: { name: 'h0', dims: [c.P.x0.length, CONFIG.d] },
          code: PIPELINE_CODE,
          heatmap: heat('h0', c.P.x0, c.P.tokens, channelLabels),
        },
        vars: { shape: shapeStr(c.P.x0) },
      }),
      ...[0, 1].map((li) => (c: Ctx): StageView => {
        const L = c.P.layers[li];
        return {
          scene: stream(c, L.afterFfn, c.P.tokens, { arcs: L.heads[0].probs }),
          tele: {
            shape: { name: `h${li + 1}`, dims: [L.afterFfn.length, CONFIG.d] },
            code: PIPELINE_CODE,
            heatmap: heat(fill(c.lab.probsHead, { h: 1 }), L.heads[0].probs, c.P.tokens, c.P.tokens, 'prob'),
          },
          vars: { n: li + 1, L: CONFIG.layers },
        };
      }),
      (c) => {
        const top = argmax(c.P.probs);
        return {
          scene: vocabRow(c.P.probs, 4, { glow: [top], positiveOnly: true }),
          tele: {
            shape: { name: 'probs', dims: [CONFIG.vocab] },
            code: PIPELINE_CODE,
            topk: topk(c.P.probs, vocabLabels, 6, pct, c.lab.topkToy, top),
          },
          vars: { L: CONFIG.layers, ql: QWEN.layers, top: VOCAB[top] },
        };
      },
    ],
  },
];

const PIPELINE_CODE = `x = embed[ids]
for layer in layers:            # ${CONFIG.layers} here, ${QWEN.layers} in Qwen2.5-0.5B
    x = x + layer.attn(norm(x))  # job 1: mix across tokens
    x = x + layer.ffn(norm(x))   # job 2: think per token
logits = norm(x) @ embed.T`;

function avgRowCos(a: Mat, b: Mat): number {
  return a.reduce((s, row, i) => s + cosine(row, b[i]), 0) / a.length;
}
