import { Cpu, Download, Gauge, HardDriveDownload, Loader2, Play, Trash2, Zap } from 'lucide-react';
import type { Dict, Lang } from '../i18n';
import { fill } from '../i18n';
import { LAB_STAGES, stageUses } from '../lab/labStages';
import { MAX_TOKENS, QCFG, type Backend, type QwenTrace } from '../qwen/config';
import type { Qwen } from '../qwen/useQwen';
import { WEIGHTS_BYTES } from '../qwen/weights';
import type { Speech } from '../speech/speech';
import { SpeakButton } from './SpeakButton';

export const fmtMB = (b: number) => `${Math.round(b / 1e6).toLocaleString("en-US")} MB`;

interface Props {
  d: Dict;
  lang: Lang;
  speech: Speech;
  qwen: Qwen;
  stage: number;
  onStage: (s: number) => void;
  prompt: string;
  onPrompt: (p: string) => void;
  backend: Backend;
  onBackend: (b: Backend) => void;
  layer: number;
  onLayer: (l: number) => void;
  head: number;
  onHead: (h: number) => void;
  runs: Partial<Record<Backend, QwenTrace>>;
  busy: boolean;
  onLoad: () => void;
  onRun: () => void;
  onRunBank: () => void;
  onRunBoth: () => void;
  onClear: () => void;
}

export function LabPanel(p: Props) {
  const { d, qwen } = p;
  const L = d.lab;
  const uses = stageUses(p.stage);
  const ready = qwen.phase === 'ready';
  const phaseName = { tokenizer: L.phaseTokenizer, weights: L.phaseWeights, 'gpu-upload': L.phaseGpu };
  const backendName = (b: Backend) => (b === 'gpu' ? L.gpu : L.cpu);

  return (
    <aside className="glass flex min-h-0 flex-col rounded-lg">
      <div className="hud-label flex items-center justify-between border-b border-sky-400/10 px-3 py-2">
        <span>{L.title}</span>
      </div>
      <div className="min-h-0 flex-1 space-y-3 overflow-y-auto p-3">
        <div className="flex items-start gap-2">
          <div className="min-w-0 flex-1 space-y-1.5 text-[13px] leading-relaxed text-slate-300">
            {L.briefing.map((t, i) => (
              <p key={i}>{t}</p>
            ))}
          </div>
          <SpeakButton d={d} lang={p.lang} speech={p.speech} id={`lab-brief-${p.lang}`} text={[L.title + '.', ...L.briefing].join(' ')} />
        </div>

        {!ready && (
          <section className="rounded-lg border border-amber-400/30 bg-amber-400/5 p-3">
            <h3 className="mb-1 flex items-center gap-1.5 text-[14px] font-semibold text-amber-200">
              <HardDriveDownload className="h-4 w-4" aria-hidden />
              {L.setupTitle}
            </h3>
            <p className="mb-2 text-[12.5px] leading-relaxed text-slate-300">
              {qwen.cached ? L.setupCached : fill(L.setupBody, { size: fmtMB(WEIGHTS_BYTES) })}
            </p>
            {qwen.phase !== 'loading' && (
              <button
                type="button"
                className="btn w-full border-amber-400/50 bg-amber-400/15 text-amber-100"
                onClick={p.onLoad}
                disabled={qwen.phase === 'probing'}
              >
                <Download className="h-4 w-4" aria-hidden />
                {qwen.cached ? L.loadCached : fill(L.download, { size: fmtMB(WEIGHTS_BYTES) })}
              </button>
            )}
            {qwen.progress && <ProgressBar label={phaseName[qwen.progress.phase]} {...qwen.progress} />}
            {qwen.phase === 'loading' && !qwen.progress && <Loader2 className="mx-auto h-5 w-5 animate-spin text-amber-300" />}
          </section>
        )}

        {qwen.error && <p className="rounded-md border border-rose-400/40 bg-rose-500/10 px-2 py-1.5 text-[12.5px] text-rose-200">{qwen.error}</p>}

        {ready && (
          <section className="space-y-2">
            <label className="hud-label block" htmlFor="lab-prompt">
              {L.prompt} <span className="normal-case tracking-normal text-slate-500">(≤ {MAX_TOKENS} tokens)</span>
            </label>
            <textarea
              id="lab-prompt"
              rows={2}
              value={p.prompt}
              onChange={(e) => p.onPrompt(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && !e.shiftKey) {
                  e.preventDefault();
                  if (!p.busy) p.onRun();
                }
              }}
              className="num w-full resize-none rounded-md border border-sky-400/20 bg-black/40 px-2 py-1.5 text-[13px] text-slate-100 outline-none focus:border-sky-400/60"
            />
            <div className="flex flex-wrap items-center gap-2">
              <span className="hud-label">{L.backend}</span>
              <div role="group" aria-label={L.backend} className="flex overflow-hidden rounded-md border border-sky-400/20">
                {(['gpu', 'cpu'] as Backend[]).map((b) => (
                  <button
                    key={b}
                    type="button"
                    aria-pressed={p.backend === b}
                    disabled={b === 'gpu' && !qwen.gpu}
                    onClick={() => p.onBackend(b)}
                    title={b === 'gpu' ? (qwen.gpu?.adapter ?? L.noWebgpu) : undefined}
                    className={`flex items-center gap-1 whitespace-nowrap px-2.5 py-1 text-[12.5px] transition-colors disabled:opacity-40 ${
                      p.backend === b ? 'bg-sky-500/25 text-sky-100' : 'text-slate-400 hover:bg-slate-800/70'
                    }`}
                  >
                    {b === 'gpu' ? <Zap className="h-3.5 w-3.5" aria-hidden /> : <Cpu className="h-3.5 w-3.5" aria-hidden />}
                    {backendName(b)}
                  </button>
                ))}
              </div>
              <button type="button" className="btn ml-auto border-emerald-400/40 bg-emerald-500/15 text-emerald-100" onClick={p.onRun} disabled={p.busy}>
                {p.busy ? <Loader2 className="h-4 w-4 animate-spin" aria-hidden /> : <Play className="h-4 w-4" aria-hidden />}
                {L.run}
              </button>
            </div>
            {!qwen.gpu && <p className="text-[12px] text-slate-400">{L.noWebgpu}</p>}
            {qwen.running && (
              <ProgressBar
                label={fill(L.running, { backend: backendName(qwen.running.backend), done: qwen.running.done, total: qwen.running.total })}
                loaded={qwen.running.done}
                total={qwen.running.total}
                plain
              />
            )}
            {qwen.progress?.phase === 'gpu-upload' && <ProgressBar label={L.phaseGpu} {...qwen.progress} />}
            <div className="flex flex-wrap gap-x-3 gap-y-1 text-[12px] text-slate-400">
              {(['gpu', 'cpu'] as Backend[]).map(
                (b) =>
                  p.runs[b] && (
                    <span key={b} className="num flex items-center gap-1" title={p.runs[b]!.backendLabel}>
                      <Gauge className="h-3.5 w-3.5" aria-hidden />
                      {fill(L.lastRun, { backend: backendName(b), ms: Math.round(p.runs[b]!.ms).toLocaleString('en-US') })}
                    </span>
                  ),
              )}
            </div>
            <div className="grid grid-cols-1 gap-1.5">
              <button type="button" className="btn justify-start" onClick={p.onRunBank} disabled={p.busy}>
                {L.runBank}
              </button>
              <button type="button" className="btn justify-start" onClick={p.onRunBoth} disabled={p.busy || !qwen.gpu}>
                {L.runBoth}
              </button>
            </div>
          </section>
        )}

        {ready && uses.layer && (
          <Slider id="lab-layer" label={L.layer} value={p.layer} min={p.stage === 2 ? 1 : 0} max={QCFG.layers} onChange={p.onLayer} />
        )}
        {ready && uses.head && <Slider id="lab-head" label={L.head} value={p.head} min={1} max={QCFG.heads} onChange={p.onHead} />}

        <ol className="space-y-0.5">
          {Array.from({ length: LAB_STAGES }, (_, i) => (
            <li key={i}>
              <button
                type="button"
                onClick={() => p.onStage(i)}
                aria-current={i === p.stage ? 'step' : undefined}
                className={`flex w-full items-center gap-2 rounded-md px-2 py-1.5 text-left text-[14px] transition-colors ${
                  i === p.stage ? 'bg-sky-500/15 text-sky-100 ring-1 ring-sky-400/30' : 'text-slate-300 hover:bg-slate-800/60'
                }`}
              >
                <span className="num w-5 shrink-0 text-[12px] text-slate-400">{String(i + 1).padStart(2, '0')}</span>
                <span className="min-w-0 flex-1 truncate" title={L.stages[i].title}>
                  {L.stages[i].title}
                </span>
              </button>
            </li>
          ))}
        </ol>

        {qwen.cached && (
          <button
            type="button"
            className="flex items-center gap-1.5 text-[12px] text-slate-500 hover:text-rose-300"
            onClick={() => {
              if (window.confirm(L.clearConfirm)) p.onClear();
            }}
          >
            <Trash2 className="h-3.5 w-3.5" aria-hidden />
            {L.clearCache}
          </button>
        )}
      </div>
    </aside>
  );
}

function ProgressBar({ label, loaded, total, plain }: { label: string; loaded: number; total: number; plain?: boolean }) {
  const frac = total > 0 ? Math.min(1, loaded / total) : 0;
  return (
    <div className="mt-2">
      <div className="mb-0.5 flex justify-between text-[12px] text-slate-300">
        <span>{label}</span>
        <span className="num">{plain ? `${Math.round(frac * 100)}%` : `${fmtMB(loaded)} / ${fmtMB(total)}`}</span>
      </div>
      <div className="h-1.5 overflow-hidden rounded bg-slate-800">
        <div className="h-full rounded bg-amber-400 transition-[width]" style={{ width: `${frac * 100}%` }} />
      </div>
    </div>
  );
}

function Slider(props: { id: string; label: string; value: number; min: number; max: number; onChange: (v: number) => void }) {
  return (
    <div>
      <label htmlFor={props.id} className="hud-label mb-0.5 flex justify-between">
        <span>{props.label}</span>
        <span className="num normal-case tracking-normal text-amber-300">
          {props.value} / {props.max}
        </span>
      </label>
      <input
        id={props.id}
        type="range"
        min={props.min}
        max={props.max}
        step={1}
        value={props.value}
        onChange={(e) => props.onChange(Number(e.target.value))}
        className="w-full"
      />
    </div>
  );
}
