// Download the official Qwen2.5-0.5B files from Hugging Face, keep them in the Cache API,
// and expose the BF16 tensors as zero-copy Uint16Array views.

export const MODEL_REPO = 'Qwen/Qwen2.5-0.5B';
export const WEIGHTS_URL = `https://huggingface.co/${MODEL_REPO}/resolve/main/model.safetensors`;
export const TOKENIZER_URL = `https://huggingface.co/${MODEL_REPO}/resolve/main/tokenizer.json`;
export const WEIGHTS_BYTES = 988_097_824;
const CACHE_NAME = 'tdeck-qwen2.5-0.5b-v1';

export type Progress = (loaded: number, total: number) => void;

async function openCache(): Promise<Cache | null> {
  try {
    return 'caches' in self ? await caches.open(CACHE_NAME) : null;
  } catch {
    return null; // e.g. opaque origins, private modes
  }
}

export async function isCached(): Promise<boolean> {
  const cache = await openCache();
  if (!cache) return false;
  const [w, t] = await Promise.all([cache.match(WEIGHTS_URL), cache.match(TOKENIZER_URL)]);
  return !!w && !!t;
}

export async function clearCache(): Promise<void> {
  try {
    await caches.delete(CACHE_NAME);
  } catch {
    /* ignore */
  }
}

/** Fetch a file, from the cache if present, otherwise from the network (and store it). */
export async function fetchCached(url: string, onProgress?: Progress, expected = 0): Promise<ArrayBuffer> {
  const cache = await openCache();
  const hit = cache ? await cache.match(url) : undefined;
  if (hit) {
    const buf = await hit.arrayBuffer();
    onProgress?.(buf.byteLength, buf.byteLength);
    return buf;
  }
  const res = await fetch(url);
  if (!res.ok || !res.body) throw new Error(`download failed: HTTP ${res.status}`);
  const total = Number(res.headers.get('content-length')) || expected;
  const out = new Uint8Array(total);
  const reader = res.body.getReader();
  let loaded = 0;
  let extra: Uint8Array[] | null = null; // only used if the server lied about the length
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (!extra && loaded + value.length <= total) out.set(value, loaded);
    else (extra ??= []).push(value);
    loaded += value.length;
    onProgress?.(loaded, total);
  }
  let bytes = out;
  if (extra || loaded !== total) {
    bytes = new Uint8Array(loaded);
    bytes.set(out.subarray(0, Math.min(total, loaded)));
    let off = Math.min(total, loaded);
    for (const chunk of extra ?? []) {
      bytes.set(chunk, off);
      off += chunk.length;
    }
  }
  if (cache) {
    try {
      await cache.put(url, new Response(bytes, { headers: { 'content-type': 'application/octet-stream' } }));
    } catch {
      /* quota exceeded: keep working without the cache */
    }
  }
  return bytes.buffer as ArrayBuffer;
}

export interface TensorInfo {
  name: string;
  shape: number[];
  /** byte offset of the data inside the file buffer */
  offset: number;
  bytes: number;
}

export class SafeTensors {
  readonly tensors = new Map<string, TensorInfo>();

  constructor(readonly buffer: ArrayBuffer) {
    const view = new DataView(buffer);
    const headerLen = Number(view.getBigUint64(0, true));
    const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 8, headerLen))) as Record<
      string,
      { dtype: string; shape: number[]; data_offsets: [number, number] }
    >;
    const base = 8 + headerLen;
    for (const [name, t] of Object.entries(header)) {
      if (name === '__metadata__') continue;
      if (t.dtype !== 'BF16') throw new Error(`unexpected dtype ${t.dtype} for ${name}`);
      this.tensors.set(name, { name, shape: t.shape, offset: base + t.data_offsets[0], bytes: t.data_offsets[1] - t.data_offsets[0] });
    }
  }

  info(name: string): TensorInfo {
    const t = this.tensors.get(name);
    if (!t) throw new Error(`missing tensor ${name}`);
    return t;
  }

  /** Raw BF16 values (no copy). */
  bf16(name: string): Uint16Array {
    const t = this.info(name);
    return new Uint16Array(this.buffer, t.offset, t.bytes / 2);
  }

  /** Small tensors (norms, biases) decoded to float32. */
  f32(name: string): Float32Array {
    return bf16ToF32(this.bf16(name));
  }
}

export function bf16ToF32(src: Uint16Array): Float32Array {
  const u32 = new Uint32Array(src.length);
  for (let i = 0; i < src.length; i++) u32[i] = src[i] << 16;
  return new Float32Array(u32.buffer);
}
