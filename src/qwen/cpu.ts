// CPU code path: plain TypeScript in a Web Worker. Each BF16 weight row is widened to float32 once
// and then dotted with every token row, so the 1 GB of weights is streamed exactly once per pass.

import type { LinearSpec, MatmulBackend } from './config';
import type { SafeTensors } from './weights';

export class CpuBackend implements MatmulBackend {
  readonly kind = 'cpu' as const;
  readonly label: string;
  private biasCache = new Map<string, Float32Array>();

  constructor(private st: SafeTensors) {
    const cores = typeof navigator !== 'undefined' ? navigator.hardwareConcurrency : 0;
    this.label = cores ? `CPU · Web Worker (${cores} threads available, 1 used)` : 'CPU · Web Worker';
  }

  private bias(name: string): Float32Array {
    let b = this.biasCache.get(name);
    if (!b) {
      b = this.st.f32(name);
      this.biasCache.set(name, b);
    }
    return b;
  }

  async linearMany(x: Float32Array, T: number, specs: LinearSpec[]): Promise<Float32Array[]> {
    return specs.map((s) => this.linear(x, T, s));
  }

  private linear(x: Float32Array, T: number, spec: LinearSpec): Float32Array {
    const info = this.st.info(spec.weight);
    const [N, K] = info.shape;
    const W = this.st.bf16(spec.weight);
    const b = spec.bias ? this.bias(spec.bias) : null;
    const y = new Float32Array(T * N);
    const row = new Float32Array(K);
    const rowBits = new Uint32Array(row.buffer);
    for (let n = 0; n < N; n++) {
      const off = n * K;
      for (let k = 0; k < K; k++) rowBits[k] = W[off + k] << 16;
      const bn = b ? b[n] : 0;
      for (let t = 0; t < T; t++) {
        const xo = t * K;
        let s = 0;
        for (let k = 0; k < K; k++) s += x[xo + k] * row[k];
        y[t * N + n] = s + bn;
      }
    }
    return y;
  }

  dispose(): void {
    this.biasCache.clear();
  }
}
