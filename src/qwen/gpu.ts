// GPU code path: WebGPU compute shaders. The BF16 checkpoint is uploaded as-is (two values per u32)
// and widened to float32 inside the shader; accumulation is float32. Norms, RoPE and the small
// attention softmax stay in TypeScript (shared with the CPU path), only the matmuls run here.

import { MAX_TOKENS, type LinearSpec, type MatmulBackend } from './config';
import type { SafeTensors } from './weights';

const WG = 64;

const SHADER = /* wgsl */ `
struct Params { T: u32, K: u32, N: u32, hasBias: u32 }

@group(0) @binding(0) var<storage, read> X: array<f32>;        // [T, K]
@group(0) @binding(1) var<storage, read> W: array<u32>;        // [N, K] as packed bf16 pairs
@group(0) @binding(2) var<storage, read> B: array<u32>;        // [N] packed bf16 (or a dummy)
@group(0) @binding(3) var<storage, read_write> Y: array<f32>;  // [T, N]
@group(0) @binding(4) var<uniform> P: Params;

const WG: u32 = ${WG}u;
const MAXT: u32 = ${MAX_TOKENS}u;
var<workgroup> part: array<f32, ${WG * MAX_TOKENS}>;

fn bf16(word: u32, hi: bool) -> f32 {
  if (hi) { return bitcast<f32>(word & 0xffff0000u); }
  return bitcast<f32>(word << 16u);
}

// One workgroup per output column n. Its 64 threads split the K axis (coalesced weight reads),
// then reduce their partial sums for every token in workgroup memory.
@compute @workgroup_size(${WG})
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_index) lid: u32) {
  let n = wg.x + wg.y * nwg.x;
  if (n >= P.N) { return; }
  var acc: array<f32, ${MAX_TOKENS}>;
  for (var t = 0u; t < MAXT; t++) { acc[t] = 0.0; }
  let words = P.K / 2u;
  let base = n * words;
  for (var w = lid; w < words; w += WG) {
    let packed = W[base + w];
    let w0 = bf16(packed, false);
    let w1 = bf16(packed, true);
    let k = w * 2u;
    for (var t = 0u; t < P.T; t++) {
      let xo = t * P.K + k;
      acc[t] += X[xo] * w0 + X[xo + 1u] * w1;
    }
  }
  for (var t = 0u; t < P.T; t++) { part[t * WG + lid] = acc[t]; }
  workgroupBarrier();
  for (var s = WG / 2u; s > 0u; s = s >> 1u) {
    if (lid < s) {
      for (var t = 0u; t < P.T; t++) { part[t * WG + lid] += part[t * WG + lid + s]; }
    }
    workgroupBarrier();
  }
  if (lid == 0u) {
    var b = 0.0;
    if (P.hasBias == 1u) { b = bf16(B[n / 2u], (n & 1u) == 1u); }
    for (var t = 0u; t < P.T; t++) { Y[t * P.N + n] = part[t * WG] + b; }
  }
}
`;

interface Slot {
  out: GPUBuffer;
  stage: GPUBuffer;
  params: GPUBuffer;
  n: number;
}

export interface GpuInfo {
  adapter: string;
  maxBinding: number;
}

export async function probeWebGpu(): Promise<GpuInfo | null> {
  try {
    if (!('gpu' in navigator) || !navigator.gpu) return null;
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) return null;
    const info = adapter.info;
    const name = [info?.vendor, info?.architecture, info?.description].filter(Boolean).join(' ') || 'WebGPU adapter';
    return { adapter: name, maxBinding: adapter.limits.maxStorageBufferBindingSize };
  } catch {
    return null;
  }
}

export class GpuBackend implements MatmulBackend {
  readonly kind = 'gpu' as const;
  readonly label: string;
  private weights = new Map<string, GPUBuffer>();
  private shapes = new Map<string, [number, number]>();
  private slots = new Map<string, Slot>();
  private xBuf: GPUBuffer;
  private dummy: GPUBuffer;
  private pipeline: GPUComputePipeline;

  private constructor(private device: GPUDevice, label: string) {
    this.label = label;
    this.pipeline = device.createComputePipeline({
      layout: 'auto',
      compute: { module: device.createShaderModule({ code: SHADER }), entryPoint: 'main' },
    });
    // Largest input: [MAX_TOKENS, ffn=4864] float32.
    this.xBuf = device.createBuffer({ size: MAX_TOKENS * 4864 * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this.dummy = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE });
  }

  static async create(st: SafeTensors, onProgress?: (done: number, total: number) => void): Promise<GpuBackend> {
    if (!navigator.gpu) throw new Error('WebGPU is not available in this browser');
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) throw new Error('no WebGPU adapter');
    let largest = 0;
    for (const t of st.tensors.values()) largest = Math.max(largest, t.bytes);
    if (adapter.limits.maxStorageBufferBindingSize < largest || adapter.limits.maxBufferSize < largest) {
      throw new Error(
        `GPU buffer limit ${(adapter.limits.maxStorageBufferBindingSize / 2 ** 20).toFixed(0)} MB is below the ${(largest / 2 ** 20).toFixed(0)} MB embedding table`,
      );
    }
    const device = await adapter.requestDevice({
      requiredLimits: { maxStorageBufferBindingSize: largest, maxBufferSize: largest },
    });
    const info = adapter.info;
    const name = [info?.vendor, info?.architecture, info?.description].filter(Boolean).join(' ');
    const gb = new GpuBackend(device, name ? `GPU · WebGPU (${name})` : 'GPU · WebGPU');

    // Upload every matrix and bias (norm gains stay on the CPU side).
    const list = [...st.tensors.values()].filter((t) => t.shape.length === 2 || t.name.endsWith('.bias'));
    const total = list.reduce((s, t) => s + t.bytes, 0);
    let done = 0;
    let sinceFlush = 0;
    for (const t of list) {
      const buf = device.createBuffer({ size: t.bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(buf, 0, new Uint8Array(st.buffer, t.offset, t.bytes));
      gb.weights.set(t.name, buf);
      if (t.shape.length === 2) gb.shapes.set(t.name, [t.shape[0], t.shape[1]]);
      done += t.bytes;
      sinceFlush += t.bytes;
      onProgress?.(done, total);
      if (sinceFlush > 64 * 2 ** 20) {
        sinceFlush = 0;
        await device.queue.onSubmittedWorkDone(); // keep the browser's staging memory bounded
      }
    }
    await device.queue.onSubmittedWorkDone();
    return gb;
  }

  private slot(key: string, n: number): Slot {
    let s = this.slots.get(key);
    if (!s) {
      const bytes = MAX_TOKENS * n * 4;
      s = {
        n,
        out: this.device.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC }),
        stage: this.device.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }),
        params: this.device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }),
      };
      this.slots.set(key, s);
    }
    return s;
  }

  async linearMany(x: Float32Array, T: number, specs: LinearSpec[]): Promise<Float32Array[]> {
    if (T > MAX_TOKENS) throw new Error(`at most ${MAX_TOKENS} tokens`);
    const dev = this.device;
    const K = this.shapes.get(specs[0].weight)![1];
    dev.queue.writeBuffer(this.xBuf, 0, x.buffer, x.byteOffset, T * K * 4);
    const enc = dev.createCommandEncoder();
    const used: { s: Slot; bytes: number }[] = [];
    specs.forEach((spec, i) => {
      const [N, k2] = this.shapes.get(spec.weight)!;
      if (k2 !== K) throw new Error('linearMany specs must share the input width');
      const s = this.slot(`${N}:${i}`, N);
      dev.queue.writeBuffer(s.params, 0, new Uint32Array([T, K, N, spec.bias ? 1 : 0]));
      const bind = dev.createBindGroup({
        layout: this.pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.xBuf } },
          { binding: 1, resource: { buffer: this.weights.get(spec.weight)! } },
          { binding: 2, resource: { buffer: spec.bias ? this.weights.get(spec.bias)! : this.dummy } },
          { binding: 3, resource: { buffer: s.out } },
          { binding: 4, resource: { buffer: s.params } },
        ],
      });
      const pass = enc.beginComputePass();
      pass.setPipeline(this.pipeline);
      pass.setBindGroup(0, bind);
      const gx = Math.min(N, 65535);
      pass.dispatchWorkgroups(gx, Math.ceil(N / gx));
      pass.end();
      const bytes = T * N * 4;
      enc.copyBufferToBuffer(s.out, 0, s.stage, 0, bytes);
      used.push({ s, bytes });
    });
    dev.queue.submit([enc.finish()]);
    return Promise.all(
      used.map(async ({ s, bytes }) => {
        await s.stage.mapAsync(GPUMapMode.READ, 0, bytes);
        const out = new Float32Array(s.stage.getMappedRange(0, bytes).slice(0));
        s.stage.unmap();
        return out;
      }),
    );
  }

  dispose(): void {
    for (const b of this.weights.values()) b.destroy();
    for (const s of this.slots.values()) {
      s.out.destroy();
      s.stage.destroy();
      s.params.destroy();
    }
    this.xBuf.destroy();
    this.dummy.destroy();
    this.device.destroy();
  }
}
