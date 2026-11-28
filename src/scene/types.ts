export interface SceneSpec {
  /** Identity of the grid layout. When it changes, bars are rebuilt and the camera refits. */
  layout: string;
  /** rows[position][channel]: x = position (token / vocab entry), z = channel, height = value. */
  rows: number[][];
  /** One label per position, drawn under its column. */
  labels: string[];
  /** World units per value unit. */
  scale: number;
  /** Positions to highlight; the others are dimmed. */
  glow?: number[];
  /** Attention weights [query][key]; drawn as amber arcs with opacity = weight. */
  arcs?: number[][];
  /** Values are probabilities (all ≥ 0). */
  positiveOnly?: boolean;
}
