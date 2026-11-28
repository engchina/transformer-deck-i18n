// Read-aloud for all three UI languages, using the browser's Web Speech API (speechSynthesis).
// No audio files and no network calls: the voices come from the browser / operating system.

import { useCallback, useEffect, useRef, useState } from 'react';
import type { Lang } from '../i18n/types';

export const LOCALE: Record<Lang, string> = { en: 'en-US', zh: 'zh-CN', ja: 'ja-JP' };

const synth: SpeechSynthesis | null =
  typeof window !== 'undefined' && 'speechSynthesis' in window ? window.speechSynthesis : null;

function normLang(l: string): string {
  return l.replace('_', '-').toLowerCase();
}

/** Pick the most natural-sounding installed voice for a language. */
export function pickVoice(voices: SpeechSynthesisVoice[], lang: Lang): SpeechSynthesisVoice | null {
  const want = normLang(LOCALE[lang]);
  const base = want.split('-')[0];
  const matches = voices.filter((v) => {
    const vl = normLang(v.lang);
    if (lang === 'zh') return vl === 'zh-cn' || vl === 'cmn-cn' || vl === 'zh-hans' || vl.startsWith('cmn-hans') || vl === 'zh';
    return vl === want || vl.startsWith(base + '-') || vl === base;
  });
  // Mainland-Mandarin first for zh; then fall back to any Chinese voice (zh-TW, zh-HK).
  const pool = matches.length ? matches : lang === 'zh' ? voices.filter((v) => normLang(v.lang).startsWith('zh')) : [];
  if (!pool.length) return null;
  const score = (v: SpeechSynthesisVoice) => {
    let s = 0;
    if (/natural|neural|online|premium|enhanced/i.test(v.name)) s += 4; // Edge / macOS high-quality voices
    if (/google/i.test(v.name)) s += 3;
    if (normLang(v.lang) === want) s += 2;
    if (v.default) s += 1;
    return s;
  };
  return [...pool].sort((a, b) => score(b) - score(a))[0];
}

/** Turn symbols and notation into words the speech engine can read. */
export function speakable(text: string, lang: Lang): string {
  const R: Record<Lang, [RegExp, string][]> = {
    en: [
      [/−∞|-∞/g, ' minus infinity '],
      [/q·kᵀ/g, ' q dot k transpose '],
      [/ᵀ/g, ' transpose '],
      [/√/g, ' square root of '],
      [/→/g, ' to '],
      [/×/g, ' by '],
      [/ @ /g, ' times '],
    ],
    zh: [
      [/−∞|-∞/g, '负无穷'],
      [/q·kᵀ/g, ' q 点乘 k 的转置 '],
      [/ᵀ/g, ' 转置 '],
      [/√/g, '根号'],
      [/→/g, '到'],
      [/×/g, '乘'],
      [/ @ /g, ' 乘 '],
    ],
    ja: [
      [/−∞|-∞/g, 'マイナス無限大'],
      [/q·kᵀ/g, ' q と k 転置の内積 '],
      [/ᵀ/g, ' 転置 '],
      [/√/g, 'ルート'],
      [/→/g, '、'],
      [/×/g, 'かける'],
      [/ @ /g, ' かける '],
    ],
  };
  let s = text;
  for (const [re, rep] of R[lang]) s = s.replace(re, rep);
  return s
    .replace(/<unk>/g, ' unk ')
    .replace(/Ġ/g, '')
    .replace(/[·|_]/g, ' ')
    .replace(/[—–]/g, ', ')
    .replace(/["'`]/g, '')
    .replace(/\s+/g, ' ')
    .trim();
}

/** Split into sentence-sized chunks: Chrome cuts off single utterances that run longer than ~15 s. */
function chunks(text: string): string[] {
  return text
    .split(/(?<=[.!?。！？；;])\s*/)
    .map((t) => t.trim())
    .filter(Boolean);
}

export interface Speech {
  supported: boolean;
  hasVoice: boolean;
  voiceName: string | null;
  /** id of the text currently being read, or null. */
  speakingId: string | null;
  speak: (text: string, id: string, onEnd?: () => void) => void;
  stop: () => void;
}

export function useSpeech(lang: Lang): Speech {
  const [voices, setVoices] = useState<SpeechSynthesisVoice[]>(() => synth?.getVoices() ?? []);
  const [speakingId, setSpeakingId] = useState<string | null>(null);
  const runRef = useRef(0); // bumps on every speak/stop so stale callbacks are ignored

  useEffect(() => {
    if (!synth) return;
    const load = () => setVoices(synth.getVoices());
    load();
    synth.addEventListener('voiceschanged', load);
    return () => synth.removeEventListener('voiceschanged', load);
  }, []);

  const voice = pickVoice(voices, lang);

  const stop = useCallback(() => {
    runRef.current++;
    synth?.cancel();
    setSpeakingId(null);
  }, []);

  const speak = useCallback(
    (text: string, id: string, onEnd?: () => void) => {
      if (!synth) return;
      const run = ++runRef.current;
      synth.cancel();
      const parts = chunks(speakable(text, lang));
      if (!parts.length) return;
      setSpeakingId(id);
      parts.forEach((part, i) => {
        const u = new SpeechSynthesisUtterance(part);
        u.lang = LOCALE[lang];
        if (voice) u.voice = voice;
        u.rate = lang === 'en' ? 1 : 1.05;
        if (i === parts.length - 1) {
          const done = () => {
            if (run !== runRef.current) return;
            setSpeakingId(null);
            onEnd?.();
          };
          u.onend = done;
          u.onerror = done;
        }
        synth.speak(u);
      });
    },
    [lang, voice],
  );

  // Stop when the language changes or the component unmounts.
  useEffect(() => stop, [lang, stop]);

  return { supported: !!synth, hasVoice: !!voice, voiceName: voice?.name ?? null, speakingId, speak, stop };
}

const NARRATE_KEY = 'tdeck.narrate';

export function loadNarrate(): boolean {
  try {
    return localStorage.getItem(NARRATE_KEY) === '1';
  } catch {
    return false;
  }
}

export function saveNarrate(on: boolean): void {
  try {
    localStorage.setItem(NARRATE_KEY, on ? '1' : '0');
  } catch {
    /* storage blocked */
  }
}
