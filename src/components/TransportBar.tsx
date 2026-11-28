import { ChevronLeft, ChevronRight, Pause, Play, Swords, Volume2, VolumeX } from 'lucide-react';
import type { Dict } from '../i18n';

interface Props {
  d: Dict;
  stage: number;
  stages: number;
  playing: boolean;
  onPrev: () => void;
  onNext: () => void;
  onPlay: () => void;
  onStage: (i: number) => void;
  onChallenge: () => void;
  solved: boolean;
  narrate: boolean;
  narrateAvailable: boolean;
  onNarrate: () => void;
  showChallenge?: boolean;
}

export function TransportBar({
  d, stage, stages, playing, onPrev, onNext, onPlay, onStage, onChallenge, solved, narrate, narrateAvailable, onNarrate, showChallenge = true,
}: Props) {
  return (
    <footer className="glass flex flex-wrap items-center gap-3 rounded-lg px-3 py-2">
      <div className="flex items-center gap-1.5">
        <button type="button" className="btn" onClick={onPrev} disabled={stage === 0} aria-label={d.ui.prev} title={d.ui.prev}>
          <ChevronLeft className="h-4 w-4" />
        </button>
        <button type="button" className="btn" onClick={onPlay} aria-label={playing ? d.ui.pause : d.ui.play} title={playing ? d.ui.pause : d.ui.play}>
          {playing ? <Pause className="h-4 w-4" /> : <Play className="h-4 w-4" />}
        </button>
        <button
          type="button"
          className="btn"
          onClick={onNext}
          disabled={stage === stages - 1}
          aria-label={d.ui.next}
          title={d.ui.next}
        >
          <ChevronRight className="h-4 w-4" />
        </button>
      </div>
      <div className="flex min-w-0 flex-1 items-center gap-2">
        <span className="hud-label hidden sm:inline">{d.ui.stage}</span>
        <span className="num text-xs text-slate-300">
          {stage + 1}/{stages}
        </span>
        <div className="flex items-center gap-1.5">
          {Array.from({ length: stages }, (_, i) => (
            <button
              key={i}
              type="button"
              onClick={() => onStage(i)}
              aria-label={`${d.ui.stage} ${i + 1}`}
              aria-current={i === stage ? 'step' : undefined}
              className={`h-2.5 rounded-full transition-all ${
                i === stage ? 'w-6 bg-amber-400' : i < stage ? 'w-2.5 bg-sky-400/70' : 'w-2.5 bg-slate-700'
              }`}
            />
          ))}
        </div>
      </div>
      {narrateAvailable && (
        <button
          type="button"
          onClick={onNarrate}
          aria-pressed={narrate}
          title={d.ui.narrateHint}
          className={`btn ml-auto ${narrate ? 'border-amber-400/50 bg-amber-400/15 text-amber-200' : ''}`}
        >
          {narrate ? <Volume2 className="h-4 w-4" aria-hidden /> : <VolumeX className="h-4 w-4" aria-hidden />}
          <span className="hidden sm:inline">{d.ui.narrate}</span>
        </button>
      )}
      {showChallenge && (
        <button
          type="button"
          onClick={onChallenge}
          className={`btn ${narrateAvailable ? '' : 'ml-auto'} border-amber-400/40 px-4 font-semibold tracking-wide ${
            solved ? 'text-emerald-300' : 'bg-amber-400/15 text-amber-200 hover:bg-amber-400/25'
          }`}
        >
          <Swords className="h-4 w-4" aria-hidden />
          {d.ui.challenge}
          <kbd className="num hidden rounded border border-slate-600 px-1 text-[11.5px] text-slate-400 sm:inline">C</kbd>
        </button>
      )}
    </footer>
  );
}
