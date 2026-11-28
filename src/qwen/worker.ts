// Web Worker that owns the 1 GB of weights and runs both code paths off the UI thread.
import { MAX_TOKENS, type Backend, type MatmulBackend } from './config';
import { CpuBackend } from './cpu';
import { qwenForward } from './forward';
import { GpuBackend, probeWebGpu } from './gpu';
import type { FromWorker, ToWorker } from './protocol';
import { QwenTokenizer } from './tokenizer';
import { SafeTensors, TOKENIZER_URL, WEIGHTS_BYTES, WEIGHTS_URL, clearCache, fetchCached, isCached } from './weights';

const post = (m: FromWorker) => (self as unknown as { postMessage(m: FromWorker): void }).postMessage(m);

let st: SafeTensors | null = null;
let tok: QwenTokenizer | null = null;
const backends: Partial<Record<Backend, MatmulBackend>> = {};
let queue: Promise<unknown> = Promise.resolve();

async function load(): Promise<void> {
  if (st && tok) return post({ type: 'loaded' });
  const tj = await fetchCached(TOKENIZER_URL, (l, t) => post({ type: 'progress', phase: 'tokenizer', loaded: l, total: t }));
  tok = new QwenTokenizer(JSON.parse(new TextDecoder().decode(tj)));
  const wb = await fetchCached(WEIGHTS_URL, (l, t) => post({ type: 'progress', phase: 'weights', loaded: l, total: t }), WEIGHTS_BYTES);
  st = new SafeTensors(wb);
  post({ type: 'loaded' });
}

async function backend(kind: Backend): Promise<MatmulBackend> {
  if (!st) throw new Error('model not loaded');
  const have = backends[kind];
  if (have) return have;
  const made =
    kind === 'gpu'
      ? await GpuBackend.create(st, (l, t) => post({ type: 'progress', phase: 'gpu-upload', loaded: l, total: t }))
      : new CpuBackend(st);
  backends[kind] = made;
  return made;
}

async function run(id: number, prompt: string, kind: Backend): Promise<void> {
  if (!st || !tok) throw new Error('model not loaded');
  const { ids } = tok.encode(prompt);
  if (!ids.length) throw new Error('empty prompt');
  if (ids.length > MAX_TOKENS) throw new Error(`prompt is ${ids.length} tokens; the limit is ${MAX_TOKENS}`);
  const tokens = ids.map((i) => tok!.decodeToken(i));
  const be = await backend(kind);
  const trace = await qwenForward(st, be, prompt, ids, tokens, {
    onLayer: (done, total) => post({ type: 'layer', id, done, total }),
  });
  // Top 50 logits at the last position, decoded here because the tokenizer lives in the worker.
  const V = trace.logits.length / trace.T;
  const last = trace.logits.subarray((trace.T - 1) * V, trace.T * V);
  const idx = Array.from({ length: V }, (_, i) => i);
  idx.sort((a, b) => last[b] - last[a]);
  trace.top = idx.slice(0, 50).map((i) => ({ id: i, text: tok!.decodeToken(i), logit: last[i] }));
  trace.tokenizerSize = tok.vocabSize;
  post({ type: 'result', id, trace });
}

self.onmessage = (e: MessageEvent<ToWorker>) => {
  const m = e.data;
  // One job at a time: runs share the weights and the GPU buffers.
  queue = queue.then(async () => {
    try {
      if (m.type === 'probe') post({ type: 'probe', cached: await isCached(), gpu: await probeWebGpu() });
      else if (m.type === 'load') await load();
      else if (m.type === 'run') await run(m.id, m.prompt, m.backend);
      else if (m.type === 'clear') {
        for (const b of Object.values(backends)) b?.dispose();
        delete backends.cpu;
        delete backends.gpu;
        st = null;
        tok = null;
        await clearCache();
        post({ type: 'cleared' });
      }
    } catch (err) {
      post({ type: 'error', id: m.type === 'run' ? m.id : undefined, message: err instanceof Error ? err.message : String(err) });
    }
  });
};
