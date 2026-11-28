import { MISSIONS } from '../missions/missions';

export interface Progress {
  mission: number;
  stage: number;
  solved: boolean[];
  /** Result of the first scored attempt per mission. */
  first: ('hit' | 'miss' | null)[];
  hits: number;
  shots: number;
  /** Seconds played. Stops counting once every mission is solved. */
  elapsed: number;
}

const KEY = 'tdeck.progress.v1';
const N = MISSIONS.length;

export function freshProgress(): Progress {
  return {
    mission: 0,
    stage: 0,
    solved: new Array<boolean>(N).fill(false),
    first: new Array<'hit' | 'miss' | null>(N).fill(null),
    hits: 0,
    shots: 0,
    elapsed: 0,
  };
}

export function loadProgress(): Progress {
  try {
    const raw = localStorage.getItem(KEY);
    if (!raw) return freshProgress();
    const p = JSON.parse(raw) as Partial<Progress>;
    const base = freshProgress();
    const ok = Array.isArray(p.solved) && p.solved.length === N && Array.isArray(p.first) && p.first.length === N;
    if (!ok) return base;
    const mission = clampInt(p.mission, 0, N - 1);
    return {
      mission,
      stage: clampInt(p.stage, 0, MISSIONS[mission].stages.length - 1),
      solved: p.solved!.map(Boolean),
      first: p.first!.map((v) => (v === 'hit' || v === 'miss' ? v : null)),
      hits: clampInt(p.hits, 0, 1e6),
      shots: clampInt(p.shots, 0, 1e6),
      elapsed: clampInt(p.elapsed, 0, 1e9),
    };
  } catch {
    return freshProgress();
  }
}

export function saveProgress(p: Progress): void {
  try {
    localStorage.setItem(KEY, JSON.stringify(p));
  } catch {
    /* storage blocked */
  }
}

export function clearProgress(): void {
  try {
    localStorage.removeItem(KEY);
  } catch {
    /* storage blocked */
  }
}

function clampInt(v: unknown, lo: number, hi: number): number {
  const n = typeof v === 'number' && Number.isFinite(v) ? Math.floor(v) : lo;
  return Math.min(hi, Math.max(lo, n));
}

export const TIME_LIMIT = 900;

/** Full 0.1 if t ≤ 900 s, otherwise 0.1 × (2 − t/900), floored at 0. */
export function timePoint(t: number): number {
  return t <= TIME_LIMIT ? 0.1 : Math.max(0, 0.1 * (2 - t / TIME_LIMIT));
}

export interface ScoreBreakdown {
  solvedFrac: number;
  accuracy: number;
  time: number;
  allSolved: boolean;
  total: number; // 0..1
}

/**
 * Score = 0.6 × fraction solved + 0.3 × first-try accuracy (hits / shots) + 0.1 × time point.
 * The time point is the time taken to finish, so it is only awarded once every mission is solved.
 */
export function score(p: Progress): ScoreBreakdown {
  const solvedFrac = p.solved.filter(Boolean).length / N;
  const accuracy = p.shots > 0 ? p.hits / p.shots : 0;
  const allSolved = p.solved.every(Boolean);
  const time = allSolved ? timePoint(p.elapsed) : 0;
  return { solvedFrac, accuracy, time, allSolved, total: 0.6 * solvedFrac + 0.3 * accuracy + time };
}
