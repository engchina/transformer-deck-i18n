// A real, tiny decoder-only transformer computed in the browser.
// Shapes follow Qwen2.5 in spirit: RMSNorm pre-norm, RoPE on q/k, causal attention,
// a ReLU FFN (Qwen uses SwiGLU), and an output head tied to the embedding table.
// The weights come from a seeded PRNG: they are untrained.

import {
  add,
  cols,
  gaussian,
  matmul,
  mulberry32,
  randMat,
  softmax,
  transpose,
  type Mat,
  type Vec,
} from './math';

export const VOCAB = [
  '<unk>', 'the', 'capital', 'of', 'france', 'is', 'paris', 'london', 'berlin', 'rome', 'city',
  'a', 'river', 'bank', 'money', 'i', 'sat', 'on', 'put', 'in', 'my', '.',
] as const;

export const CONFIG = {
  vocab: VOCAB.length,
  d: 8,
  heads: 2,
  headDim: 4,
  layers: 2,
  ffn: 32,
  ropeBase: 10000,
  eps: 1e-6,
  seed: 42,
} as const;

/** Real Qwen2.5-0.5B numbers, for comparison captions. */
export const QWEN = {
  vocab: 151936,
  d: 896,
  layers: 24,
  heads: 14,
  kvHeads: 2,
  headDim: 64,
  ffn: 4864,
} as const;

const TOKEN_ID = new Map<string, number>(VOCAB.map((w, i) => [w, i]));

/** Lowercase, split on whitespace, split off '.', map unknown words to <unk> (id 0). */
export function tokenize(text: string): { tokens: string[]; ids: number[] } {
  const words = text.toLowerCase().replace(/\./g, ' . ').split(/\s+/).filter(Boolean);
  const ids = words.map((w) => TOKEN_ID.get(w) ?? 0);
  return { tokens: ids.map((id) => VOCAB[id]), ids };
}

export interface LayerWeights {
  g1: Vec;
  wq: Mat;
  wk: Mat;
  wv: Mat;
  wo: Mat;
  g2: Vec;
  w1: Mat;
  w2: Mat;
}

export interface Weights {
  embed: Mat;
  layers: LayerWeights[];
  gFinal: Vec;
}

export function initWeights(seed: number = CONFIG.seed): Weights {
  const normal = gaussian(mulberry32(seed));
  const { vocab, d, ffn, layers } = CONFIG;
  const ones = () => new Array<number>(d).fill(1);
  return {
    embed: randMat(vocab, d, 0.8, normal),
    layers: Array.from({ length: layers }, () => ({
      g1: ones(),
      wq: randMat(d, d, 1 / Math.sqrt(d), normal),
      wk: randMat(d, d, 1 / Math.sqrt(d), normal),
      wv: randMat(d, d, 1 / Math.sqrt(d), normal),
      wo: randMat(d, d, 1 / Math.sqrt(d), normal),
      g2: ones(),
      w1: randMat(d, ffn, 1 / Math.sqrt(d), normal),
      w2: randMat(ffn, d, 1 / Math.sqrt(ffn), normal),
    })),
    gFinal: ones(),
  };
}

export function rmsNorm(x: Mat, g: Vec): Mat {
  return x.map((row) => {
    const ms = row.reduce((s, v) => s + v * v, 0) / row.length;
    const inv = 1 / Math.sqrt(ms + CONFIG.eps);
    return row.map((v, j) => v * inv * g[j]);
  });
}

/** Rotary position embedding, "rotate-half" layout as in Qwen/LLaMA, applied per head. */
export function rope(x: Mat): Mat {
  const { heads, headDim, ropeBase } = CONFIG;
  const half = headDim / 2;
  return x.map((row, pos) => {
    const out = row.slice();
    for (let h = 0; h < heads; h++) {
      const o = h * headDim;
      for (let i = 0; i < half; i++) {
        const theta = pos * Math.pow(ropeBase, (-2 * i) / headDim);
        const c = Math.cos(theta);
        const s = Math.sin(theta);
        const a = row[o + i];
        const b = row[o + i + half];
        out[o + i] = a * c - b * s;
        out[o + i + half] = b * c + a * s;
      }
    }
    return out;
  });
}

/** Position-wise feed-forward network: relu(x @ W1) @ W2. Works on any number of rows. */
export function ffn(x: Mat, lw: LayerWeights): { hidden: Mat; out: Mat } {
  const hidden = matmul(x, lw.w1).map((row) => row.map((v) => Math.max(0, v)));
  return { hidden, out: matmul(hidden, lw.w2) };
}

export interface HeadTrace {
  scores: Mat; // q·kᵀ/√d
  masked: Mat; // future positions set to -Infinity
  probs: Mat; // softmax rows
  out: Mat; // probs @ v_head
}

export interface LayerTrace {
  input: Mat;
  attnIn: Mat; // RMSNorm(input)
  q: Mat;
  k: Mat;
  v: Mat;
  heads: HeadTrace[];
  concat: Mat;
  attnOut: Mat;
  afterAttn: Mat;
  ffnIn: Mat;
  ffnHidden: Mat;
  ffnOut: Mat;
  afterFfn: Mat;
}

export interface Trace {
  text: string;
  tokens: string[];
  ids: number[];
  x0: Mat;
  layers: LayerTrace[];
  finalNorm: Mat;
  logits: Mat; // [T, vocab]
  probs: Vec; // softmax of the last row
}

export function forward(w: Weights, text: string): Trace {
  const { tokens, ids } = tokenize(text);
  const { heads, headDim } = CONFIG;
  const x0 = ids.map((id) => w.embed[id].slice());
  let x = x0;
  const layers: LayerTrace[] = [];

  for (const lw of w.layers) {
    const input = x;
    const attnIn = rmsNorm(input, lw.g1);
    const q = rope(matmul(attnIn, lw.wq));
    const k = rope(matmul(attnIn, lw.wk));
    const v = matmul(attnIn, lw.wv);
    const headTraces: HeadTrace[] = [];
    const headOuts: Mat[] = [];
    for (let h = 0; h < heads; h++) {
      const qh = cols(q, h * headDim, (h + 1) * headDim);
      const kh = cols(k, h * headDim, (h + 1) * headDim);
      const vh = cols(v, h * headDim, (h + 1) * headDim);
      const scores = matmul(qh, transpose(kh)).map((row) => row.map((s) => s / Math.sqrt(headDim)));
      const masked = scores.map((row, i) => row.map((s, j) => (j > i ? -Infinity : s)));
      const probs = masked.map((row) => softmax(row));
      const out = matmul(probs, vh);
      headTraces.push({ scores, masked, probs, out });
      headOuts.push(out);
    }
    const concat = headOuts[0].map((_, i) => headOuts.flatMap((ho) => ho[i]));
    const attnOut = matmul(concat, lw.wo);
    const afterAttn = add(input, attnOut);
    const ffnIn = rmsNorm(afterAttn, lw.g2);
    const { hidden: ffnHidden, out: ffnOut } = ffn(ffnIn, lw);
    const afterFfn = add(afterAttn, ffnOut);
    layers.push({
      input, attnIn, q, k, v, heads: headTraces, concat, attnOut, afterAttn,
      ffnIn, ffnHidden, ffnOut, afterFfn,
    });
    x = afterFfn;
  }

  const finalNorm = rmsNorm(x, w.gFinal);
  const logits = matmul(finalNorm, transpose(w.embed));
  const probs = softmax(logits[logits.length - 1]);
  return { text, tokens, ids, x0, layers, finalNorm, logits, probs };
}
