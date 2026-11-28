// Small dense-matrix helpers. Matrices are row-major arrays: m[row][col].

export type Vec = number[];
export type Mat = number[][];

/** mulberry32: a tiny seeded PRNG returning floats in [0, 1). */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Standard normal samples via Box–Muller. */
export function gaussian(rand: () => number): () => number {
  return () => {
    const u = Math.max(rand(), 1e-12);
    const v = rand();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  };
}

export function randMat(rows: number, cols: number, std: number, normal: () => number): Mat {
  return Array.from({ length: rows }, () => Array.from({ length: cols }, () => normal() * std));
}

export function matmul(a: Mat, b: Mat): Mat {
  const n = a.length;
  const k = b.length;
  const m = b[0].length;
  const out: Mat = Array.from({ length: n }, () => new Array<number>(m).fill(0));
  for (let i = 0; i < n; i++) {
    for (let p = 0; p < k; p++) {
      const aip = a[i][p];
      if (aip === 0) continue;
      const bp = b[p];
      const oi = out[i];
      for (let j = 0; j < m; j++) oi[j] += aip * bp[j];
    }
  }
  return out;
}

export function transpose(a: Mat): Mat {
  return a[0].map((_, j) => a.map((row) => row[j]));
}

export function add(a: Mat, b: Mat): Mat {
  return a.map((row, i) => row.map((v, j) => v + b[i][j]));
}

export function cols(a: Mat, start: number, end: number): Mat {
  return a.map((row) => row.slice(start, end));
}

export function dot(a: Vec, b: Vec): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

export function norm(a: Vec): number {
  return Math.sqrt(dot(a, a));
}

export function cosine(a: Vec, b: Vec): number {
  return dot(a, b) / (norm(a) * norm(b));
}

export function softmax(row: Vec, temperature = 1): Vec {
  const scaled = row.map((v) => v / temperature);
  const mx = Math.max(...scaled.filter((v) => Number.isFinite(v)));
  const ex = scaled.map((v) => (Number.isFinite(v) ? Math.exp(v - mx) : 0));
  const sum = ex.reduce((s, v) => s + v, 0);
  return ex.map((v) => v / sum);
}

export function maxAbs(m: Mat): number {
  let mx = 0;
  for (const row of m) for (const v of row) if (Number.isFinite(v)) mx = Math.max(mx, Math.abs(v));
  return mx;
}

export function frobenius(m: Mat): number {
  let s = 0;
  for (const row of m) for (const v of row) s += v * v;
  return Math.sqrt(s);
}

export function argmax(v: Vec): number {
  let best = 0;
  for (let i = 1; i < v.length; i++) if (v[i] > v[best]) best = i;
  return best;
}
