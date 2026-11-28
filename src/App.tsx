import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { AlertTriangle, Cpu, Trophy, Zap } from 'lucide-react';
import { ChallengeModal } from './components/ChallengeModal';
import { LabPanel } from './components/LabPanel';
import { SpeakButton } from './components/SpeakButton';
import { MissionPanel } from './components/MissionPanel';
import { Telemetry } from './components/Telemetry';
import { TopBar } from './components/TopBar';
import { TransportBar } from './components/TransportBar';
import { Viewport } from './components/Viewport';
import { clearProgress, freshProgress, loadProgress, saveProgress, score, type Progress } from './game/progress';
import { fill, loadLang, resolveDict, saveLang, type Lang } from './i18n';
import { MISSIONS, buildBase, buildCtx } from './missions/missions';
import { CONFIG } from './model/model';
import { loadNarrate, saveNarrate, useSpeech } from './speech/speech';
import { LAB_BANK_A, LAB_BANK_B, LAB_PROMPT, LAB_STAGES, buildLab, type LabNeed } from './lab/labStages';
import type { Backend, QwenTrace } from './qwen/config';
import { useQwen } from './qwen/useQwen';
import { WEIGHTS_BYTES } from './qwen/weights';
import { fmtMB } from './components/LabPanel';
import type { SceneSpec } from './scene/types';
import type { Telemetry as Tele } from './missions/missions';

type Mode = 'toy' | 'real';
const MODE_KEY = 'tdeck.mode';
function loadMode(): Mode {
  try {
    return localStorage.getItem(MODE_KEY) === 'real' ? 'real' : 'toy';
  } catch {
    return 'toy';
  }
}

const PLAY_MS = 3800;
/** Pause after a narrated caption before the next stage starts. */
const AFTER_SPEECH_MS = 700;

export default function App() {
  const [lang, setLang] = useState<Lang>(loadLang);
  const [progress, setProgress] = useState<Progress>(loadProgress);
  const [temperature, setTemperature] = useState(1);
  const [playing, setPlaying] = useState(false);
  const [challengeOpen, setChallengeOpen] = useState(false);
  // Whether the open challenge is practice (mission was already solved when it was opened).
  const [practice, setPractice] = useState(false);
  const [narrate, setNarrate] = useState(loadNarrate);
  // id of the last caption whose narration finished; play mode waits for it.
  const [spokenId, setSpokenId] = useState<string | null>(null);

  // ---- real-model lab state ----
  const [mode, setMode] = useState<Mode>(loadMode);
  const isLab = mode === 'real';
  const qwen = useQwen(isLab);
  const [labStage, setLabStage] = useState(0);
  const [labLayer, setLabLayer] = useState(1);
  const [labHead, setLabHead] = useState(1);
  const [labPrompt, setLabPrompt] = useState(LAB_PROMPT);
  const [labBackend, setLabBackend] = useState<Backend>('gpu');
  const [labMain, setLabMain] = useState<QwenTrace | undefined>();
  const [labRuns, setLabRuns] = useState<Partial<Record<Backend, QwenTrace>>>({});
  const [labBank, setLabBank] = useState<[QwenTrace, QwenTrace] | undefined>();
  const [labBusy, setLabBusy] = useState(false);
  const [welcome, setWelcome] = useState(() => {
    try {
      return localStorage.getItem('tdeck.welcomed') !== '1';
    } catch {
      return true;
    }
  });
  const closeWelcome = () => {
    setWelcome(false);
    try {
      localStorage.setItem('tdeck.welcomed', '1');
    } catch {
      /* storage blocked */
    }
  };
  const lastLabScene = useRef<SceneSpec | null>(null);

  const d = useMemo(() => resolveDict(lang), [lang]);
  const base = useMemo(() => buildBase(), []);
  const ctx = useMemo(() => buildCtx(d.labels, temperature, base), [d, temperature, base]);

  const { mission, stage } = progress;
  const def = MISSIONS[mission];
  const view = useMemo(() => def.stages[stage](ctx), [def, stage, ctx]);
  const labView = useMemo(
    () =>
      isLab
        ? qwen.phase !== 'ready'
          ? ({ need: 'model' } as { need: LabNeed })
          : buildLab(labStage, {
              lab: d.lab,
              labels: d.labels,
              main: labMain,
              gpu: labRuns.gpu,
              cpu: labRuns.cpu,
              bank: labBank,
              layer: labLayer,
              head: labHead,
              T: temperature,
            })
        : null,
    [isLab, qwen.phase, labStage, d, labMain, labRuns, labBank, labLayer, labHead, temperature],
  );
  const labNeedText: Record<LabNeed, string> = { model: d.lab.needModel, run: d.lab.needRun, bank: d.lab.needBank, both: d.lab.needBoth };
  let activeScene: SceneSpec = view.scene;
  let activeTele: Tele = view.tele;
  let caption = fill(d.missions[mission].stages[stage] ?? '', view.vars);
  let labNeed: LabNeed | null = null;
  if (labView) {
    if ('need' in labView) {
      labNeed = labView.need;
      activeScene = lastLabScene.current ?? view.scene;
      activeTele = {};
      caption = labNeedText[labView.need];
    } else {
      activeScene = labView.scene;
      lastLabScene.current = labView.scene;
      activeTele = labView.tele;
      caption = fill(d.lab.stages[labStage].caption, labView.vars).trim();
    }
  }
  const nStages = isLab ? LAB_STAGES : def.stages.length;
  const curStage = isLab ? labStage : stage;
  const stageTitle = isLab ? d.lab.stages[labStage].title : d.missions[mission].title;
  const sc = score(progress);
  const solvedNow = progress.solved[mission];
  const speech = useSpeech(lang);
  const { speak, stop: stopSpeech } = speech;
  const captionId = isLab ? `lab-${lang}-${labStage}-${labNeed ?? 'ok'}` : `cap-${lang}-${mission}-${stage}`;
  const captionRef = useRef(caption);
  captionRef.current = caption;
  const narrating = narrate && speech.supported;

  useEffect(() => saveNarrate(narrate), [narrate]);

  const openChallenge = useCallback(() => {
    if (isLab) return;
    stopSpeech();
    setPlaying(false);
    setPractice(solvedNow);
    setChallengeOpen(true);
  }, [solvedNow, stopSpeech, isLab]);

  // Narration: read each new stage caption once (temperature changes do not re-trigger it).
  useEffect(() => {
    if (!narrating || challengeOpen) return;
    speak(captionRef.current, captionId, () => setSpokenId(captionId));
  }, [narrating, challengeOpen, captionId, speak]);

  // Turning narration off, or leaving the mission, stops the voice.
  useEffect(() => {
    if (!narrate) stopSpeech();
  }, [narrate, stopSpeech]);

  useEffect(() => {
    document.documentElement.lang = lang === 'zh' ? 'zh-CN' : lang;
    saveLang(lang);
  }, [lang]);

  useEffect(() => saveProgress(progress), [progress]);

  // Clock: counts while the tab is visible, stops once every mission is solved.
  useEffect(() => {
    if (sc.allSolved || isLab) return;
    const id = window.setInterval(() => {
      if (document.visibilityState === 'visible') setProgress((p) => ({ ...p, elapsed: p.elapsed + 1 }));
    }, 1000);
    return () => window.clearInterval(id);
  }, [sc.allSolved, isLab]);

  const setStage = useCallback((s: number) => {
    setProgress((p) => ({ ...p, stage: Math.max(0, Math.min(MISSIONS[p.mission].stages.length - 1, s)) }));
  }, []);

  const goStage = useCallback(
    (s: number) => (isLab ? setLabStage(Math.max(0, Math.min(LAB_STAGES - 1, s))) : setStage(s)),
    [isLab, setStage],
  );

  useEffect(() => {
    try {
      localStorage.setItem(MODE_KEY, mode);
    } catch {
      /* storage blocked */
    }
    setPlaying(false);
    stopSpeech();
  }, [mode, stopSpeech]);

  // ---- lab actions ----
  const runLab = useCallback(
    async (job: () => Promise<void>) => {
      setLabBusy(true);
      try {
        await job();
      } catch {
        /* the error is shown from qwen.error */
      } finally {
        setLabBusy(false);
      }
    },
    [],
  );
  const { run: qwenRun } = qwen;
  const labRunMain = useCallback(
    (prompt = labPrompt, backend = labBackend) =>
      runLab(async () => {
        const tr = await qwenRun(prompt, backend);
        setLabMain(tr);
        setLabRuns((r) => ({ ...r, [backend]: tr }));
      }),
    [runLab, qwenRun, labPrompt, labBackend],
  );
  const labRunBank = useCallback(
    () =>
      runLab(async () => {
        const a = await qwenRun(LAB_BANK_A, labBackend);
        const b = await qwenRun(LAB_BANK_B, labBackend);
        setLabBank([a, b]);
        setLabStage(6);
      }),
    [runLab, qwenRun, labBackend],
  );
  const labRunBoth = useCallback(
    () =>
      runLab(async () => {
        const g = await qwenRun(labPrompt, 'gpu');
        const c = await qwenRun(labPrompt, 'cpu');
        setLabRuns({ gpu: g, cpu: c });
        setLabMain(labBackend === 'cpu' ? c : g);
        setLabStage(7);
      }),
    [runLab, qwenRun, labPrompt, labBackend],
  );
  const labLoad = useCallback(() => {
    if (!qwen.cached && !window.confirm(fill(d.lab.downloadConfirm, { size: fmtMB(WEIGHTS_BYTES) }))) return;
    qwen.load();
  }, [qwen, d]);

  // Prefer the GPU path when WebGPU exists; otherwise CPU.
  useEffect(() => {
    if (qwen.phase === 'idle' && !qwen.gpu) setLabBackend('cpu');
  }, [qwen.phase, qwen.gpu]);

  // First run happens automatically once the model is ready.
  const autoRan = useRef(false);
  useEffect(() => {
    if (qwen.phase === 'ready' && !labMain && !labBusy && !autoRan.current) {
      autoRan.current = true;
      void labRunMain();
    }
  }, [qwen.phase, labMain, labBusy, labRunMain]);

  const selectMission = useCallback((i: number) => {
    setPlaying(false);
    setProgress((p) => ({ ...p, mission: i, stage: 0 }));
  }, []);

  // Auto-play through the stages.
  useEffect(() => {
    if (!playing) return;
    if (curStage >= nStages - 1) {
      setPlaying(false);
      return;
    }
    if (narrating) {
      // Wait for the caption to finish; fall back after 30 s in case the engine never reports the end.
      const wait = spokenId === captionId ? AFTER_SPEECH_MS : 30000;
      const id = window.setTimeout(() => goStage(curStage + 1), wait);
      return () => window.clearTimeout(id);
    }
    const id = window.setTimeout(() => goStage(curStage + 1), PLAY_MS);
    return () => window.clearTimeout(id);
  }, [playing, curStage, nStages, goStage, narrating, spokenId, captionId]);

  // Keyboard: ← → stages, Space play, C challenge. The modal handles 1–4 itself.
  useEffect(() => {
    if (challengeOpen) return;
    const onKey = (e: KeyboardEvent) => {
      const el = e.target as HTMLElement | null;
      if (el && (el.tagName === 'INPUT' || el.tagName === 'TEXTAREA' || el.isContentEditable)) return;
      if (e.altKey || e.ctrlKey || e.metaKey) return;
      if (e.key === 'ArrowLeft') {
        e.preventDefault();
        setPlaying(false);
        goStage(curStage - 1);
      } else if (e.key === 'ArrowRight') {
        e.preventDefault();
        setPlaying(false);
        // Past the last stage of an unsolved mission, → opens the challenge.
        if (!isLab && curStage === nStages - 1 && !solvedNow) openChallenge();
        else goStage(curStage + 1);
      } else if (e.key === ' ') {
        e.preventDefault();
        setPlaying((v) => !v);
      } else if (e.key === 'c' || e.key === 'C') {
        e.preventDefault();
        openChallenge();
      } else if (e.key === 'v' || e.key === 'V') {
        e.preventDefault();
        if (speech.speakingId === captionId) stopSpeech();
        else speak(captionRef.current, captionId);
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [challengeOpen, curStage, nStages, isLab, solvedNow, goStage, openChallenge, speech.speakingId, captionId, speak, stopSpeech]);

  const onPick = (choice: number) => {
    setProgress((p) => {
      const i = p.mission;
      if (p.solved[i]) return p; // practice
      const ok = choice === MISSIONS[i].answer;
      const next = { ...p, solved: p.solved.slice(), first: p.first.slice() };
      if (p.first[i] === null) {
        next.first[i] = ok ? 'hit' : 'miss';
        next.shots = p.shots + 1;
        if (ok) next.hits = p.hits + 1;
      }
      if (ok) next.solved[i] = true;
      return next;
    });
  };

  const onReset = () => {
    if (!window.confirm(d.ui.resetConfirm)) return;
    clearProgress();
    setPlaying(false);
    setChallengeOpen(false);
    setTemperature(1);
    setProgress(freshProgress());
  };

  return (
    <div className="flex min-h-screen flex-col lg:h-screen">
      <TopBar
        d={d}
        lang={lang}
        onLang={setLang}
        mission={mission}
        total={MISSIONS.length}
        hits={progress.hits}
        shots={progress.shots}
        elapsed={progress.elapsed}
        score={sc}
        onReset={onReset}
        mode={mode}
        onMode={setMode}
      />

      <main className="grid flex-1 grid-cols-1 gap-3 p-3 lg:min-h-0 lg:grid-cols-[280px_minmax(0,1fr)_340px]">
        <div className="order-2 min-h-0 lg:order-none lg:flex lg:flex-col">
          {isLab ? (
            <LabPanel
              d={d}
              lang={lang}
              speech={speech}
              qwen={qwen}
              stage={labStage}
              onStage={(s) => {
                setPlaying(false);
                setLabStage(s);
              }}
              prompt={labPrompt}
              onPrompt={setLabPrompt}
              backend={labBackend}
              onBackend={setLabBackend}
              layer={labLayer}
              onLayer={setLabLayer}
              head={labHead}
              onHead={setLabHead}
              runs={labRuns}
              busy={labBusy || !!qwen.running}
              onLoad={labLoad}
              onRun={() => void labRunMain()}
              onRunBank={() => void labRunBank()}
              onRunBoth={() => void labRunBoth()}
              onClear={() => {
                qwen.clear();
                setLabMain(undefined);
                setLabRuns({});
                setLabBank(undefined);
              }}
            />
          ) : (
            <MissionPanel d={d} lang={lang} speech={speech} progress={progress} onSelect={selectMission} />
          )}
        </div>

        <section className="order-1 flex min-h-0 min-w-0 flex-col gap-3 lg:order-none">
          <div className="glass relative flex flex-col overflow-hidden rounded-lg sm:h-[58vh] sm:min-h-[340px] lg:h-auto lg:flex-1">
            {/* On phones the caption sits below the 3D view instead of covering its labels. */}
            <div className="relative h-[46vh] min-h-[300px] sm:absolute sm:inset-0 sm:h-auto sm:min-h-0">
            <Viewport spec={activeScene} resetLabel={d.ui.resetView} />

            <div className="pointer-events-none absolute left-3 top-3 flex items-center gap-2">
              <span className="num rounded border border-amber-400/40 bg-amber-400/10 px-2 py-0.5 text-[12px] tracking-widest text-amber-200">
                {isLab ? `LAB · ${String(labStage + 1).padStart(2, '0')}` : `M${String(mission + 1).padStart(2, '0')} · ${def.tag}`}
              </span>
              {!isLab && progress.solved[mission] && (
                <span className="num rounded border border-emerald-400/40 bg-emerald-500/10 px-2 py-0.5 text-[12px] tracking-widest text-emerald-300">
                  {progress.first[mission] === 'hit' ? d.ui.hit : d.ui.solved}
                </span>
              )}
            </div>

            {isLab ? (
              <div
                className="absolute right-3 top-3 flex max-w-[60%] items-center gap-1.5 rounded border border-emerald-400/40 bg-emerald-500/10 px-2 py-0.5 text-[12px] text-emerald-200"
                title={labMain?.backendLabel}
              >
                {labMain?.backend === 'cpu' ? <Cpu className="h-3.5 w-3.5 shrink-0" aria-hidden /> : <Zap className="h-3.5 w-3.5 shrink-0" aria-hidden />}
                <span className="truncate">
                  {fill(d.lab.badge, { backend: labMain ? (labMain.backend === 'gpu' ? d.lab.gpu : d.lab.cpu) : '—' })}
                </span>
              </div>
            ) : (
              <div
                className="absolute right-3 top-3 flex max-w-[55%] items-center gap-1.5 rounded border border-rose-400/30 bg-rose-500/10 px-2 py-0.5 text-[12px] text-rose-200"
                title={d.ui.untrainedNote}
              >
                <AlertTriangle className="h-3.5 w-3.5 shrink-0" aria-hidden />
                <span className="truncate">{fill(d.ui.untrained, { seed: CONFIG.seed })}</span>
              </div>
            )}

            {!isLab && sc.allSolved && (
              <div className="pointer-events-none absolute left-1/2 top-12 flex -translate-x-1/2 items-center gap-2 rounded-md border border-emerald-400/40 bg-emerald-500/15 px-3 py-1 text-[12px] text-emerald-200">
                <Trophy className="h-4 w-4" aria-hidden />
                {d.ui.allDone} · {d.ui.score} <span className="num">{(sc.total * 100).toFixed(1)}</span>
              </div>
            )}

            </div>

            <div className="relative flex flex-col items-start gap-2 px-3 pb-3 sm:pointer-events-none sm:absolute sm:inset-x-3 sm:bottom-3 sm:flex-row sm:items-end sm:p-0">
              <div className="glass flex max-w-2xl items-start gap-2.5 rounded-md px-3 py-2" aria-live="polite">
                <div className="min-w-0 flex-1">
                  <div className="hud-label mb-0.5">
                    {d.ui.stage} {curStage + 1}/{nStages} · {stageTitle}
                  </div>
                  <p className="text-[15px] leading-snug text-slate-100">{caption}</p>
                </div>
                <SpeakButton d={d} lang={lang} speech={speech} id={captionId} text={caption} className="mt-0.5" />
              </div>
              <div className="num ml-auto hidden shrink-0 rounded bg-black/40 px-2 py-1 text-[12px] text-slate-400 md:block">
                {d.ui.keyHints}
              </div>
            </div>
          </div>

          <TransportBar
            d={d}
            stage={curStage}
            stages={nStages}
            playing={playing}
            onPrev={() => {
              setPlaying(false);
              goStage(curStage - 1);
            }}
            onNext={() => {
              setPlaying(false);
              goStage(curStage + 1);
            }}
            onPlay={() => {
              if (curStage >= nStages - 1 && !playing) goStage(0);
              setPlaying((v) => !v);
            }}
            onStage={(i) => {
              setPlaying(false);
              goStage(i);
            }}
            onChallenge={openChallenge}
            showChallenge={!isLab}
            solved={progress.solved[mission]}
            narrate={narrate}
            narrateAvailable={speech.supported}
            onNarrate={() => setNarrate((v) => !v)}
          />
        </section>

        <div className="order-3 min-h-0 lg:order-none lg:flex lg:flex-col">
          <Telemetry d={d} tele={activeTele} temperature={temperature} onTemperature={setTemperature} />
        </div>
      </main>

      <footer className="px-4 pb-3 text-center text-[12px] leading-relaxed text-slate-400">
        <p>{isLab ? d.lab.briefing[1] : d.ui.untrainedNote}</p>
        <p>
          <a
            href="https://bingbuilds.com/AttentionBasedTransformer"
            target="_blank"
            rel="noreferrer"
            className="text-slate-400 underline decoration-slate-600 underline-offset-2 hover:text-sky-300"
          >
            {d.ui.credit}
          </a>
        </p>
      </footer>

      {welcome && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/70 p-4" onClick={closeWelcome}>
          <div
            role="dialog"
            aria-modal="true"
            aria-labelledby="welcome-title"
            onClick={(e) => e.stopPropagation()}
            className="glass w-full max-w-md rounded-xl p-5"
          >
            <div className="hud-label mb-1">{d.ui.brand}</div>
            <h2 id="welcome-title" className="mb-3 text-[18px] font-semibold text-slate-100">
              {d.ui.welcomeTitle}
            </h2>
            <ol className="mb-4 space-y-2.5">
              {[d.ui.welcome1, d.ui.welcome2, d.ui.welcome3].map((t, i) => (
                <li key={i} className="flex gap-3 text-[14px] leading-relaxed text-slate-200">
                  <span
                    className={`num flex h-6 w-6 shrink-0 items-center justify-center rounded-full border text-[12px] ${
                      i === 0 ? 'border-sky-400/60 text-sky-300' : i === 1 ? 'border-amber-400/60 text-amber-300' : 'border-emerald-400/60 text-emerald-300'
                    }`}
                  >
                    {i + 1}
                  </span>
                  <span>{t}</span>
                </li>
              ))}
            </ol>
            <div className="flex items-center justify-between gap-2">
              <div role="group" aria-label={d.ui.language} className="flex overflow-hidden rounded-md border border-sky-400/20">
                {(['en', 'zh', 'ja'] as Lang[]).map((l) => (
                  <button
                    key={l}
                    type="button"
                    aria-pressed={lang === l}
                    onClick={() => setLang(l)}
                    className={`px-2.5 py-1 text-[12px] ${lang === l ? 'bg-sky-500/25 text-sky-100' : 'text-slate-400 hover:bg-slate-800/70'}`}
                  >
                    {l === 'en' ? 'EN' : l === 'zh' ? '中文' : '日本語'}
                  </button>
                ))}
              </div>
              <button type="button" autoFocus className="btn border-amber-400 bg-amber-400 px-5 font-semibold text-slate-950 hover:bg-amber-300" onClick={closeWelcome}>
                {d.ui.start}
              </button>
            </div>
          </div>
        </div>
      )}

      {challengeOpen && (
        <ChallengeModal
          key={mission}
          d={d}
          mission={mission}
          answer={def.answer}
          alreadySolved={practice}
          lang={lang}
          speech={speech}
          isLast={mission === MISSIONS.length - 1}
          onPick={onPick}
          onClose={() => {
            stopSpeech();
            setChallengeOpen(false);
          }}
          onNextMission={() => {
            stopSpeech();
            setChallengeOpen(false);
            selectMission(Math.min(MISSIONS.length - 1, mission + 1));
          }}
        />
      )}
    </div>
  );
}
