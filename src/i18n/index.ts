import { en } from './en';
import { ja } from './ja';
import { zh } from './zh';
import type { Dict, Lang, MissionText, PartialDict } from './types';

const PARTIALS: Record<Lang, PartialDict> = { en, zh, ja };

/** Merge a partial dictionary over English, key by key. Missing keys fall back to English. */
export function resolveDict(lang: Lang): Dict {
  const p = PARTIALS[lang];
  if (lang === 'en') return en;
  const missions = en.missions.map((base, i): MissionText => {
    const m = p.missions?.[i] ?? {};
    return {
      title: m.title ?? base.title,
      briefing: m.briefing ?? base.briefing,
      stages: base.stages.map((s, j) => m.stages?.[j] ?? s),
      question: m.question ?? base.question,
      options: base.options.map((o, j) => m.options?.[j] ?? o) as MissionText['options'],
      explanation: m.explanation ?? base.explanation,
    };
  });
  return {
    ui: { ...en.ui, ...stripUndefined(p.ui) },
    labels: { ...en.labels, ...stripUndefined(p.labels) },
    missions,
    lab: {
      ...en.lab,
      ...stripUndefined(p.lab),
      stages: en.lab.stages.map((st, j) => ({ ...st, ...stripUndefined(p.lab?.stages?.[j]) })),
    },
  };
}

function stripUndefined<T extends object>(o: T | undefined): Partial<T> {
  if (!o) return {};
  return Object.fromEntries(Object.entries(o).filter(([, v]) => v !== undefined)) as Partial<T>;
}

const LANG_KEY = 'tdeck.lang';

export function loadLang(): Lang {
  try {
    const v = localStorage.getItem(LANG_KEY);
    if (v === 'en' || v === 'zh' || v === 'ja') return v;
  } catch {
    /* storage blocked */
  }
  return 'en';
}

export function saveLang(lang: Lang): void {
  try {
    localStorage.setItem(LANG_KEY, lang);
  } catch {
    /* storage blocked */
  }
}

export { fill } from './fill';
export type { Dict, Lang } from './types';
