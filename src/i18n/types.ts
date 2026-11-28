export type Lang = 'en' | 'zh' | 'ja';

export const LANGS: { id: Lang; short: string; name: string }[] = [
  { id: 'en', short: 'EN', name: 'English' },
  { id: 'zh', short: '中', name: '中文' },
  { id: 'ja', short: '日', name: '日本語' },
];

export interface MissionText {
  title: string;
  briefing: string[];
  /** One caption per stage. `{var}` placeholders are filled from the live model. */
  stages: string[];
  question: string;
  options: [string, string, string, string];
  explanation: string;
}

export interface UiText {
  brand: string;
  brandSub: string;
  mission: string;
  hits: string;
  accuracy: string;
  score: string;
  clock: string;
  reset: string;
  resetConfirm: string;
  language: string;
  missions: string;
  briefing: string;
  telemetry: string;
  shape: string;
  code: string;
  heatmap: string;
  topk: string;
  temperature: string;
  temperatureHint: string;
  prev: string;
  play: string;
  pause: string;
  next: string;
  stage: string;
  challenge: string;
  solved: string;
  hit: string;
  miss: string;
  correct: string;
  wrong: string;
  tryAgain: string;
  explanation: string;
  nextMission: string;
  close: string;
  practice: string;
  untrained: string;
  untrainedNote: string;
  realRun: string;
  keyHints: string;
  speak: string;
  stopSpeaking: string;
  narrate: string;
  narrateHint: string;
  noVoice: string;
  resetView: string;
  progress: string;
  ctaChallenge: string;
  welcomeTitle: string;
  welcome1: string;
  welcome2: string;
  welcome3: string;
  start: string;
  allDone: string;
  scoreBreakdown: string;
  timePending: string;
  credit: string;
  nothingHere: string;
}

/** Short labels used inside telemetry (heatmap titles, list titles, axis labels). */
export interface LabelText {
  probs: string;
  logits: string;
  logitsLast: string;
  probsAtT: string;
  tokenIds: string;
  embedTable: string;
  stream: string;
  q: string;
  scoresHead: string;
  maskedHead: string;
  probsHead: string;
  attnOut: string;
  ffnIn: string;
  ffnHidden: string;
  ffnOut: string;
  afterAttn: string;
  afterFfn: string;
  finalNorm: string;
  topkReal: string;
  otherTokens: string;
  topkToy: string;
  cosine: string;
  lookup: string;
  afterLayer: string;
  bankRiver: string;
  bankMoney: string;
  rowDiff: string;
  row: string;
}

/** Texts for the real-model lab (Qwen2.5-0.5B running in the browser). */
export interface LabText {
  mode: string;
  modeToy: string;
  modeReal: string;
  title: string;
  briefing: string[];
  setupTitle: string;
  setupBody: string;
  setupCached: string;
  download: string;
  loadCached: string;
  downloadConfirm: string;
  phaseTokenizer: string;
  phaseWeights: string;
  phaseGpu: string;
  backend: string;
  gpu: string;
  cpu: string;
  noWebgpu: string;
  prompt: string;
  run: string;
  running: string;
  lastRun: string;
  layer: string;
  head: string;
  runBank: string;
  runBoth: string;
  badge: string;
  needModel: string;
  needRun: string;
  needBank: string;
  needBoth: string;
  clearCache: string;
  clearConfirm: string;
  channels: string;
  refParis: string;
  yes: string;
  no: string;
  hmStream: string;
  hmProbs: string;
  hmRms: string;
  topIds: string;
  topNext: string;
  cosTitle: string;
  ffnTitle: string;
  cmpTitle: string;
  stages: { title: string; caption: string }[];
}

export interface Dict {
  ui: UiText;
  labels: LabelText;
  missions: MissionText[];
  lab: LabText;
}

export interface PartialDict {
  ui?: Partial<UiText>;
  labels?: Partial<LabelText>;
  missions?: Partial<MissionText>[];
  lab?: Partial<LabText>;
}
