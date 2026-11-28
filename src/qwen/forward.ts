// The Qwen2 forward pass, shared by both code paths. Everything except the matmuls (norms, RoPE,
// grouped-query attention, SwiGLU, residual adds) is computed here in TypeScript; the matmuls go to
// the chosen MatmulBackend (CPU or GPU). Follows transformers' Qwen2 modeling code step by step.

import { QCFG, type LayerTrace, type MatmulBackend, type QwenTrace } from './config';
import type { SafeTensors } from './weights';

const { d, heads, kvHeads, headDim, layers: NL, ffn, ropeTheta, eps } = QCFG;
const GROUP = heads / kvHeads; // 7 query heads share one k/v head

function rmsNorm(x: Float32Array, T: number, g: Float32Array): Float32Array {
  const out = new Float32Array(x.length);
  for (let t = 0; t < T; t++) {
    const o = t * d;
    let ms = 0;
    for (let i = 0; i < d; i++) ms += x[o + i] * x[o + i];
    const inv = 1 / Math.sqrt(ms / d + eps);
    for (let i = 0; i < d; i++) out[o + i] = g[i] * Math.fround(x[o + i] * inv);
  }
  return out;
}

/** Rotate-half RoPE on [T, nHeads*64], positions 0..T-1, base 1e6. In place. */
function rope(x: Float32Array, T: number, nHeads: number): void {
  const half = headDim / 2;
  const width = nHeads * headDim;
  for (let t = 0; t < T; t++) {
    for (let i = 0; i < half; i++) {
      const invFreq = Math.fround(1 / Math.pow(ropeTheta, (2 * i) / headDim));
      const ang = Math.fround(t * invFreq);
      const c = Math.fround(Math.cos(ang));
      const s = Math.fround(Math.sin(ang));
      for (let h = 0; h < nHeads; h++) {
        const o = t * width + h * headDim;
        const a = x[o + i];
        const b = x[o + i + half];
        x[o + i] = a * c - b * s;
        x[o + i + half] = b * c + a * s;
      }
    }
  }
}

function add(a: Float32Array, b: Float32Array): Float32Array {
  const out = new Float32Array(a.length);
  for (let i = 0; i < a.length; i++) out[i] = a[i] + b[i];
  return out;
}

function swiglu(gate: Float32Array, up: Float32Array): Float32Array {
  const out = new Float32Array(gate.length);
  for (let i = 0; i < gate.length; i++) {
    const g = gate[i];
    out[i] = (g / (1 + Math.exp(-g))) * up[i];
  }
  return out;
}

export interface ForwardOptions {
  onLayer?: (done: number, total: number) => void;
}

export async function qwenForward(
  st: SafeTensors,
  backend: MatmulBackend,
  prompt: string,
  ids: number[],
  tokens: string[],
  opts: ForwardOptions = {},
): Promise<QwenTrace> {
  const t0 = performance.now();
  const T = ids.length;
  const L = (i: number, n: string) => `model.layers.${i}.${n}`;

  // Embedding lookup: one row of the BF16 table per token.
  const embed = st.bf16('model.embed_tokens.weight');
  const x0 = new Float32Array(T * d);
  const x0bits = new Uint32Array(x0.buffer);
  ids.forEach((id, t) => {
    for (let i = 0; i < d; i++) x0bits[t * d + i] = embed[id * d + i] << 16;
  });

  let x: Float32Array = x0;
  const layers: LayerTrace[] = [];
  const ffnCheck: QwenTrace['ffnCheck'] = [];

  for (let li = 0; li < NL; li++) {
    // --- attention block: x = x + o_proj(attn(rms_norm(x))) ---
    const attnIn = rmsNorm(x, T, st.f32(L(li, 'input_layernorm.weight')));
    const [q, k, v] = await backend.linearMany(attnIn, T, [
      { weight: L(li, 'self_attn.q_proj.weight'), bias: L(li, 'self_attn.q_proj.bias') },
      { weight: L(li, 'self_attn.k_proj.weight'), bias: L(li, 'self_attn.k_proj.bias') },
      { weight: L(li, 'self_attn.v_proj.weight'), bias: L(li, 'self_attn.v_proj.bias') },
    ]);
    rope(q, T, heads);
    rope(k, T, kvHeads);

    const scores = new Float32Array(heads * T * T);
    const probs = new Float32Array(heads * T * T);
    const concat = new Float32Array(T * d);
    const scale = 1 / Math.sqrt(headDim);
    const kvW = kvHeads * headDim;
    for (let h = 0; h < heads; h++) {
      const kv = Math.floor(h / GROUP);
      for (let i = 0; i < T; i++) {
        const row = (h * T + i) * T;
        let mx = -Infinity;
        for (let j = 0; j < T; j++) {
          let s = 0;
          for (let e = 0; e < headDim; e++) s += q[i * d + h * headDim + e] * k[j * kvW + kv * headDim + e];
          s *= scale;
          scores[row + j] = s;
          if (j <= i && s > mx) mx = s;
        }
        let sum = 0;
        for (let j = 0; j < T; j++) {
          const p = j <= i ? Math.exp(scores[row + j] - mx) : 0; // causal mask: future → 0
          probs[row + j] = p;
          sum += p;
        }
        for (let j = 0; j <= i; j++) {
          probs[row + j] /= sum;
          const p = probs[row + j];
          for (let e = 0; e < headDim; e++) concat[i * d + h * headDim + e] += p * v[j * kvW + kv * headDim + e];
        }
      }
    }
    const [attnOut] = await backend.linearMany(concat, T, [{ weight: L(li, 'self_attn.o_proj.weight') }]);
    const afterAttn = add(x, attnOut);

    // --- MLP block: x = x + down(silu(gate(n)) * up(n)), n = rms_norm(x) ---
    const ffnIn = rmsNorm(afterAttn, T, st.f32(L(li, 'post_attention_layernorm.weight')));
    const mlp = async (inp: Float32Array, rows: number) => {
      const [gate, up] = await backend.linearMany(inp, rows, [
        { weight: L(li, 'mlp.gate_proj.weight') },
        { weight: L(li, 'mlp.up_proj.weight') },
      ]);
      const hidden = swiglu(gate, up);
      const [out] = await backend.linearMany(hidden, rows, [{ weight: L(li, 'mlp.down_proj.weight') }]);
      return { hidden, out };
    };
    const { hidden, out: ffnOut } = await mlp(ffnIn, T);
    const afterFfn = add(afterAttn, ffnOut);

    if (li === 0 || li === NL - 1) {
      const r = T - 1;
      const alone = await mlp(ffnIn.slice(r * d, (r + 1) * d), 1);
      let maxDiff = 0;
      for (let i = 0; i < d; i++) maxDiff = Math.max(maxDiff, Math.abs(alone.out[i] - ffnOut[r * d + i]));
      ffnCheck.push({ layer: li, row: r, maxDiff });
    }

    layers.push({ attnIn, q, k, v, scores, probs, attnOut, afterAttn, ffnIn, hidden, ffnOut, afterFfn });
    x = afterFfn;
    opts.onLayer?.(li + 1, NL);
  }

  const finalNorm = rmsNorm(x, T, st.f32('model.norm.weight'));
  // Tied output head: the embedding table is reused to score every vocabulary entry.
  const [logits] = await backend.linearMany(finalNorm, T, [{ weight: 'model.embed_tokens.weight' }]);

  return {
    prompt,
    backend: backend.kind,
    backendLabel: backend.label,
    T,
    ids,
    tokens,
    x0,
    layers,
    finalNorm,
    logits,
    ffnCheck,
    top: [],
    tokenizerSize: 0,
    ms: performance.now() - t0,
  };
}

export const FFN_WIDTH = ffn;
