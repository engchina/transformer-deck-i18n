import { Crosshair, RotateCcw } from 'lucide-react';
import type { Dict, Lang } from '../i18n';
import { LANGS } from '../i18n/types';
import type { ScoreBreakdown } from '../game/progress';

interface Props {
  d: Dict;
  lang: Lang;
  onLang: (l: Lang) => void;
  mission: number;
  total: number;
  hits: number;
  shots: number;
  elapsed: number;
  score: ScoreBreakdown;
  onReset: () => void;
  mode: 'toy' | 'real';
  onMode: (m: 'toy' | 'real') => void;
}

export function formatClock(s: number): string {
  const m = Math.floor(s / 60);
  const ss = s % 60;
  return `${String(m).padStart(2, '0')}:${String(ss).padStart(2, '0')}`;
}

export function TopBar({ d, lang, onLang, mission, total, hits, shots, elapsed, score, onReset, mode, onMode }: Props) {
  const acc = shots > 0 ? Math.round((hits / shots) * 100) : 0;
  return (
    <header className="glass sticky top-0 z-30 flex flex-wrap items-center gap-x-5 gap-y-2 rounded-none border-x-0 border-t-0 px-4 py-2">
      <div className="flex min-w-0 items-center gap-2">
        <Crosshair className="h-5 w-5 shrink-0 text-sky-400" aria-hidden />
        <div className="min-w-0 leading-tight">
          <div className="num truncate text-sm font-semibold tracking-[0.18em] text-sky-300">{d.ui.brand}</div>
          <div className="truncate text-[12px] text-slate-400">{d.ui.brandSub}</div>
        </div>
      </div>

      <div className="order-3 flex w-full flex-wrap items-center gap-x-5 gap-y-1 sm:order-none sm:w-auto sm:flex-1 sm:justify-center">
        <Stat label={d.ui.mission} value={`${String(mission + 1).padStart(2, '0')}/${total}`} />
        <Stat label={d.ui.hits} value={`${hits}/${shots}`} tone="text-emerald-400" />
        <Stat label={d.ui.accuracy} value={`${acc}%`} />
        <Stat
          label={d.ui.score}
          value={(score.total * 100).toFixed(1)}
          tone="text-amber-300"
          title={d.ui.scoreBreakdown + (score.allSolved ? '' : ` — ${d.ui.timePending}`)}
        />
        <Stat label={d.ui.clock} value={formatClock(elapsed)} tone={elapsed > 900 ? 'text-rose-400' : undefined} />
      </div>

      <div className="ml-auto flex items-center gap-2">
        <div role="group" aria-label={d.lab.mode} className="flex overflow-hidden rounded-md border border-emerald-400/25">
          {(['toy', 'real'] as const).map((m) => (
            <button
              key={m}
              type="button"
              aria-pressed={mode === m}
              onClick={() => onMode(m)}
              title={m === 'real' ? d.lab.title : undefined}
              className={`px-2.5 py-1 text-[12px] transition-colors ${
                mode === m ? 'bg-emerald-500/20 text-emerald-200' : 'text-slate-400 hover:bg-slate-800/70'
              }`}
            >
              {m === 'toy' ? d.lab.modeToy : d.lab.modeReal}
            </button>
          ))}
        </div>
        <div role="group" aria-label={d.ui.language} className="flex overflow-hidden rounded-md border border-sky-400/20">
          {LANGS.map((l) => (
            <button
              key={l.id}
              type="button"
              title={l.name}
              aria-pressed={lang === l.id}
              onClick={() => onLang(l.id)}
              className={`px-2.5 py-1 text-xs transition-colors ${
                lang === l.id ? 'bg-sky-500/25 text-sky-200' : 'text-slate-400 hover:bg-slate-800/70'
              }`}
            >
              {l.short}
            </button>
          ))}
        </div>
        <button type="button" className="btn" onClick={onReset} title={d.ui.reset}>
          <RotateCcw className="h-3.5 w-3.5" aria-hidden />
          <span className="hidden sm:inline">{d.ui.reset}</span>
        </button>
      </div>
    </header>
  );
}

function Stat({ label, value, tone, title }: { label: string; value: string; tone?: string; title?: string }) {
  return (
    <div className="flex items-baseline gap-1.5" title={title}>
      <span className="hud-label">{label}</span>
      <span className={`num text-sm ${tone ?? 'text-slate-100'}`}>{value}</span>
    </div>
  );
}
