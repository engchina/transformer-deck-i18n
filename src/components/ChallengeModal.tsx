import { useEffect, useRef, useState } from 'react';
import { X } from 'lucide-react';
import type { Dict, Lang } from '../i18n';
import type { Speech } from '../speech/speech';
import { SpeakButton } from './SpeakButton';

interface Props {
  d: Dict;
  mission: number;
  answer: number;
  alreadySolved: boolean;
  lang: Lang;
  speech: Speech;
  isLast: boolean;
  /** Called on each pick; the parent records scoring. */
  onPick: (choice: number, firstAttempt: boolean) => void;
  onClose: () => void;
  onNextMission: () => void;
}

export function ChallengeModal({ d, mission, answer, alreadySolved, lang, speech, isLast, onPick, onClose, onNextMission }: Props) {
  const m = d.missions[mission];
  const [wrong, setWrong] = useState<number[]>([]);
  const [done, setDone] = useState(false);
  const [first, setFirst] = useState<'hit' | 'miss' | null>(null);
  const dialogRef = useRef<HTMLDivElement>(null);

  const pick = (i: number) => {
    if (done || wrong.includes(i)) return;
    const firstAttempt = first === null;
    onPick(i, firstAttempt);
    const ok = i === answer;
    if (firstAttempt) setFirst(ok ? 'hit' : 'miss');
    if (ok) setDone(true);
    else setWrong((w) => [...w, i]);
  };

  useEffect(() => {
    dialogRef.current?.focus();
  }, []);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        onClose();
      } else if (/^[1-4]$/.test(e.key)) {
        e.preventDefault();
        pick(Number(e.key) - 1);
      } else if (e.key === 'Enter' && done && !isLast) {
        e.preventDefault();
        onNextMission();
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  });

  const showExplanation = done || wrong.length > 0;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4" onClick={onClose}>
      <div
        ref={dialogRef}
        role="dialog"
        aria-modal="true"
        aria-labelledby="challenge-q"
        tabIndex={-1}
        onClick={(e) => e.stopPropagation()}
        className="glass relative max-h-[90vh] w-full max-w-xl overflow-y-auto rounded-xl p-5 outline-none"
      >
        <button type="button" onClick={onClose} className="btn absolute right-3 top-3 p-1.5" aria-label={d.ui.close}>
          <X className="h-4 w-4" />
        </button>
        <div className="hud-label mb-1 flex items-center gap-2">
          <span>
            {d.ui.challenge} · {String(mission + 1).padStart(2, '0')}
          </span>
          {first && !alreadySolved && (
            <span
              className={`num rounded px-1.5 py-0.5 text-[12px] font-bold tracking-widest ${
                first === 'hit' ? 'bg-emerald-500/20 text-emerald-300' : 'bg-rose-500/20 text-rose-300'
              }`}
            >
              {first === 'hit' ? d.ui.hit : d.ui.miss}
            </span>
          )}
        </div>
        <div className="mb-4 flex items-start gap-2 pr-8">
          <h3 id="challenge-q" className="min-w-0 flex-1 text-[16px] font-semibold leading-snug text-slate-100">
            {m.question}
          </h3>
          <SpeakButton
            d={d}
            lang={lang}
            speech={speech}
            id={`q-${lang}-${mission}`}
            text={[m.question, ...m.options.map((o, i) => `${i + 1}. ${o}.`)].join(' ')}
          />
        </div>
        {alreadySolved && <p className="mb-3 text-[12px] text-slate-400">{d.ui.practice}</p>}
        <div className="grid gap-2">
          {m.options.map((opt, i) => {
            const isWrong = wrong.includes(i);
            const isRight = done && i === answer;
            return (
              <button
                key={i}
                type="button"
                onClick={() => pick(i)}
                disabled={done || isWrong}
                className={`flex items-start gap-3 rounded-lg border px-3 py-2.5 text-left text-[14px] transition-colors ${
                  isRight
                    ? 'border-emerald-400/60 bg-emerald-500/15 text-emerald-100'
                    : isWrong
                      ? 'border-rose-400/40 bg-rose-500/10 text-rose-200/80 line-through'
                      : 'border-sky-400/15 bg-slate-900/60 text-slate-200 hover:border-sky-400/50 hover:bg-sky-500/10'
                } disabled:cursor-default`}
              >
                <kbd className="num mt-0.5 shrink-0 rounded border border-slate-600 px-1.5 text-[12px] text-slate-400">{i + 1}</kbd>
                <span>{opt}</span>
              </button>
            );
          })}
        </div>
        <div aria-live="polite">
          {showExplanation && (
            <div
              className={`mt-4 rounded-lg border p-3 text-[14px] leading-relaxed ${
                done ? 'border-emerald-400/30 bg-emerald-500/10' : 'border-rose-400/30 bg-rose-500/10'
              }`}
            >
              <div className={`mb-1 font-semibold ${done ? 'text-emerald-300' : 'text-rose-300'}`}>
                {done ? d.ui.correct : `${d.ui.wrong} ${d.ui.tryAgain}`}
              </div>
              <div className="mb-0.5 flex items-center gap-2">
                <span className="hud-label">{d.ui.explanation}</span>
                <SpeakButton d={d} lang={lang} speech={speech} id={`ex-${lang}-${mission}`} text={m.explanation} className="h-6 w-6" />
              </div>
              <p className="text-slate-200">{m.explanation}</p>
            </div>
          )}
        </div>
        <div className="mt-4 flex justify-end gap-2">
          <button type="button" className="btn" onClick={onClose}>
            {d.ui.close}
          </button>
          {done && !isLast && (
            <button type="button" className="btn border-emerald-400/40 bg-emerald-500/15 text-emerald-200" onClick={onNextMission}>
              {d.ui.nextMission} →
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
