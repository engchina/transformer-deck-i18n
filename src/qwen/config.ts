// Qwen2.5-0.5B architecture (from the checkpoint's config.json).
export const QCFG = {
  vocab: 151936,
  d: 896,
  ffn: 4864,
  layers: 24,
  heads: 14,
  kvHeads: 2,
  headDim: 64,
  ropeTheta: 1_000_000,
  eps: 1e-6,
} as const;

/** Longest prompt the lab accepts (the GPU kernel keeps one accumulator per token). */
export const MAX_TOKENS = 32;

export type Backend = 'gpu' | 'cpu';

export interface LinearSpec {
  weight: string;
  bias?: string;
}

/**
 * The only thing that differs between the two code paths: how Y = X · Wᵀ (+ b) is computed.
 * X is [T, K] float32, W is a BF16 checkpoint tensor [N, K], Y is [T, N] float32.
 */
export interface MatmulBackend {
  readonly kind: Backend;
  readonly label: string;
  linearMany(x: Float32Array, T: number, specs: LinearSpec[]): Promise<Float32Array[]>;
  dispose(): void;
}

export interface LayerTrace {
  attnIn: Float32Array; // [T, d]
  q: Float32Array; // [T, heads*64] after RoPE
  k: Float32Array; // [T, kvHeads*64] after RoPE
  v: Float32Array; // [T, kvHeads*64]
  scores: Float32Array; // [heads, T, T] q·k/8, before the mask
  probs: Float32Array; // [heads, T, T]
  attnOut: Float32Array; // [T, d]
  afterAttn: Float32Array;
  ffnIn: Float32Array;
  hidden: Float32Array; // [T, ffn] silu(gate) * up
  ffnOut: Float32Array;
  afterFfn: Float32Array;
}

export interface QwenTrace {
  prompt: string;
  backend: Backend;
  backendLabel: string;
  T: number;
  ids: number[];
  tokens: string[]; // readable text of each token, e.g. ' Paris'
  x0: Float32Array;
  layers: LayerTrace[];
  finalNorm: Float32Array;
  logits: Float32Array; // [T, vocab]
  /** FFN on one row alone vs inside the batch, at the first and last layer. */
  ffnCheck: { layer: number; row: number; maxDiff: number }[];
  /** Highest logits at the last position, decoded (computed in the worker, which has the tokenizer). */
  top: { id: number; text: string; logit: number }[];
  /** Entries in the tokenizer (the embedding table is padded to QCFG.vocab rows). */
  tokenizerSize: number;
  ms: number;
}
