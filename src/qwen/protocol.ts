import type { Backend, QwenTrace } from './config';
import type { GpuInfo } from './gpu';

export type ToWorker =
  | { type: 'probe' }
  | { type: 'load' }
  | { type: 'run'; id: number; prompt: string; backend: Backend }
  | { type: 'clear' };

export type FromWorker =
  | { type: 'probe'; cached: boolean; gpu: GpuInfo | null }
  | { type: 'progress'; phase: 'tokenizer' | 'weights' | 'gpu-upload'; loaded: number; total: number }
  | { type: 'loaded' }
  | { type: 'layer'; id: number; done: number; total: number }
  | { type: 'result'; id: number; trace: QwenTrace }
  | { type: 'error'; id?: number; message: string }
  | { type: 'cleared' };
