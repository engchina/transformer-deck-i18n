import { CheckCircle2, Circle, XCircle } from 'lucide-react';
import type { Dict, Lang } from '../i18n';
import { fill } from '../i18n';
import type { Speech } from '../speech/speech';
import { SpeakButton } from './SpeakButton';
import type { Progress } from '../game/progress';

interface Props {
  d: Dict;
  lang: Lang;
  speech: Speech;
  progress: Progress;
  onSelect: (i: number) => void;
}

export function MissionPanel({ d, lang, speech, progress, onSelect }: Props) {
  const m = d.missions[progress.mission];
  const solvedCount = progress.solved.filter(Boolean).length;
  return (
    <aside className="glass flex min-h-0 flex-col rounded-lg">
      <div className="border-b border-sky-400/10 px-3 py-2">
        <div className="hud-label flex items-center justify-between">
          <span>{d.ui.missions}</span>
          <span className="num normal-case tracking-normal text-emerald-300">
            {fill(d.ui.progress, { n: solvedCount, N: progress.solved.length })}
          </span>
        </div>
        <div className="mt-1.5 h-1 overflow-hidden rounded bg-slate-800">
          <div
            className="h-full rounded bg-emerald-400 transition-[width] duration-500"
            style={{ width: `${(solvedCount / progress.solved.length) * 100}%` }}
          />
        </div>
      </div>
      <ol className="max-h-72 overflow-y-auto p-1.5 lg:max-h-none lg:flex-[0_1_auto]">
        {d.missions.map((mt, i) => {
          const active = i === progress.mission;
          const solved = progress.solved[i];
          const first = progress.first[i];
          return (
            <li key={i}>
              <button
                type="button"
                onClick={() => onSelect(i)}
                aria-current={active ? 'step' : undefined}
                className={`flex w-full items-center gap-2 rounded-md px-2 py-1.5 text-left text-[14px] transition-colors ${
                  active ? 'bg-sky-500/15 text-sky-100 ring-1 ring-sky-400/30' : 'text-slate-300 hover:bg-slate-800/60'
                }`}
              >
                <span className="num w-5 shrink-0 text-[12px] text-slate-400">{String(i + 1).padStart(2, '0')}</span>
                <span className="min-w-0 flex-1 truncate" title={mt.title}>{mt.title}</span>
                {solved ? (
                  first === 'hit' ? (
                    <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-400" aria-label={d.ui.hit} />
                  ) : (
                    <CheckCircle2 className="h-4 w-4 shrink-0 text-amber-300" aria-label={d.ui.solved} />
                  )
                ) : first === 'miss' ? (
                  <XCircle className="h-4 w-4 shrink-0 text-rose-400" aria-label={d.ui.miss} />
                ) : (
                  <Circle className="h-4 w-4 shrink-0 text-slate-500" aria-hidden />
                )}
              </button>
            </li>
          );
        })}
      </ol>
      <div className="min-h-0 flex-1 overflow-y-auto border-t border-sky-400/10 px-3 py-3">
        <div className="hud-label mb-1.5">{d.ui.briefing}</div>
        <div className="mb-2 flex items-start gap-2">
          <h2 className="min-w-0 flex-1 text-[15px] font-semibold text-slate-100">{m.title}</h2>
          <SpeakButton
            d={d}
            lang={lang}
            speech={speech}
            id={`brief-${lang}-${progress.mission}`}
            text={[m.title + '.', ...m.briefing].join(' ')}
          />
        </div>
        {m.briefing.map((p, i) => (
          <p key={i} className="mb-2 text-[14px] leading-relaxed text-slate-300">
            {p}
          </p>
        ))}
      </div>
    </aside>
  );
}
