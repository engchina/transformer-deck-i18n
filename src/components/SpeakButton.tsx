import { Square, Volume2 } from 'lucide-react';
import type { Dict } from '../i18n';
import { fill } from '../i18n';
import { LANGS, type Lang } from '../i18n/types';
import type { Speech } from '../speech/speech';

interface Props {
  d: Dict;
  lang: Lang;
  speech: Speech;
  id: string;
  text: string;
  className?: string;
}

/** Read-aloud toggle for one piece of text. */
export function SpeakButton({ d, lang, speech, id, text, className = '' }: Props) {
  if (!speech.supported) return null;
  const active = speech.speakingId === id;
  const langName = LANGS.find((l) => l.id === lang)?.name ?? lang;
  const title = active
    ? d.ui.stopSpeaking
    : speech.hasVoice
      ? `${d.ui.speak} · ${speech.voiceName}`
      : `${d.ui.speak} · ${fill(d.ui.noVoice, { lang: langName })}`;
  return (
    <button
      type="button"
      onClick={(e) => {
        e.stopPropagation();
        if (active) speech.stop();
        else speech.speak(text, id);
      }}
      aria-label={active ? d.ui.stopSpeaking : d.ui.speak}
      aria-pressed={active}
      title={title}
      className={`pointer-events-auto inline-flex h-7 w-7 shrink-0 items-center justify-center rounded-md border transition-colors ${
        active
          ? 'border-amber-400/60 bg-amber-400/20 text-amber-200'
          : 'border-sky-400/25 bg-slate-900/70 text-sky-300 hover:border-sky-400/60 hover:bg-sky-500/15'
      } ${speech.hasVoice ? '' : 'opacity-70'} ${className}`}
    >
      {active ? <Square className="h-3.5 w-3.5" fill="currentColor" /> : <Volume2 className="h-4 w-4" />}
    </button>
  );
}
