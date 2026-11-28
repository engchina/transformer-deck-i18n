// Main-thread side: owns the worker, exposes status / progress / results to React.
import { useCallback, useEffect, useRef, useState } from 'react';
import type { Backend, QwenTrace } from './config';
import type { GpuInfo } from './gpu';
import type { FromWorker, ToWorker } from './protocol';

export type QwenPhase = 'probing' | 'idle' | 'loading' | 'ready' | 'error';

export interface QwenState {
  phase: QwenPhase;
  cached: boolean;
  gpu: GpuInfo | null;
  progress: { phase: 'tokenizer' | 'weights' | 'gpu-upload'; loaded: number; total: number } | null;
  running: { id: number; backend: Backend; done: number; total: number } | null;
  error: string | null;
}

export interface Qwen extends QwenState {
  load: () => void;
  run: (prompt: string, backend: Backend) => Promise<QwenTrace>;
  clear: () => void;
}

export function useQwen(enabled: boolean): Qwen {
  const workerRef = useRef<Worker | null>(null);
  const pending = useRef(new Map<number, { resolve: (t: QwenTrace) => void; reject: (e: Error) => void; backend: Backend }>());
  const nextId = useRef(1);
  const [s, setS] = useState<QwenState>({ phase: 'probing', cached: false, gpu: null, progress: null, running: null, error: null });

  useEffect(() => {
    if (!enabled || workerRef.current) return;
    const w = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' });
    workerRef.current = w;
    w.onmessage = (e: MessageEvent<FromWorker>) => {
      const m = e.data;
      if (m.type === 'probe') setS((p) => ({ ...p, phase: 'idle', cached: m.cached, gpu: m.gpu }));
      else if (m.type === 'progress') setS((p) => ({ ...p, progress: { phase: m.phase, loaded: m.loaded, total: m.total } }));
      else if (m.type === 'loaded') setS((p) => ({ ...p, phase: 'ready', cached: true, progress: null, error: null }));
      else if (m.type === 'layer') setS((p) => (p.running ? { ...p, running: { ...p.running, done: m.done, total: m.total } } : p));
      else if (m.type === 'result') {
        const job = pending.current.get(m.id);
        pending.current.delete(m.id);
        setS((p) => ({ ...p, running: null, progress: null }));
        job?.resolve(m.trace);
      } else if (m.type === 'error') {
        if (m.id !== undefined) {
          const job = pending.current.get(m.id);
          pending.current.delete(m.id);
          setS((p) => ({ ...p, running: null, progress: null, error: m.message }));
          job?.reject(new Error(m.message));
        } else setS((p) => ({ ...p, phase: p.phase === 'loading' ? 'error' : p.phase, progress: null, error: m.message }));
      } else if (m.type === 'cleared') setS((p) => ({ ...p, phase: 'idle', cached: false, progress: null }));
    };
    w.onerror = (e) => setS((p) => ({ ...p, phase: 'error', error: e.message || 'worker failed' }));
    w.postMessage({ type: 'probe' } satisfies ToWorker);
  }, [enabled]);

  useEffect(
    () => () => {
      workerRef.current?.terminate();
      workerRef.current = null;
    },
    [],
  );

  const load = useCallback(() => {
    setS((p) => ({ ...p, phase: 'loading', error: null }));
    workerRef.current?.postMessage({ type: 'load' } satisfies ToWorker);
  }, []);

  const run = useCallback((prompt: string, backend: Backend) => {
    const id = nextId.current++;
    setS((p) => ({ ...p, running: { id, backend, done: 0, total: 24 }, error: null }));
    return new Promise<QwenTrace>((resolve, reject) => {
      pending.current.set(id, { resolve, reject, backend });
      workerRef.current?.postMessage({ type: 'run', id, prompt, backend } satisfies ToWorker);
    });
  }, []);

  const clear = useCallback(() => {
    workerRef.current?.postMessage({ type: 'clear' } satisfies ToWorker);
  }, []);

  return { ...s, load, run, clear };
}
