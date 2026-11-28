import { useEffect, useRef, useState } from 'react';
import { LocateFixed } from 'lucide-react';
import { GridScene, type HoverInfo } from '../scene/GridScene';
import type { SceneSpec } from '../scene/types';

export function Viewport({ spec, resetLabel }: { spec: SceneSpec; resetLabel: string }) {
  const hostRef = useRef<HTMLDivElement>(null);
  const sceneRef = useRef<GridScene | null>(null);
  const [hover, setHover] = useState<HoverInfo | null>(null);

  useEffect(() => {
    const host = hostRef.current;
    if (!host) return;
    let gs: GridScene | null = null;
    try {
      gs = new GridScene(host);
      gs.onHover = setHover;
    } catch (err) {
      console.error('WebGL unavailable', err);
    }
    sceneRef.current = gs;
    return () => {
      gs?.dispose();
      sceneRef.current = null;
    };
  }, []);

  useEffect(() => {
    sceneRef.current?.update(spec);
    setHover(null);
  }, [spec]);

  return (
    <>
      <div ref={hostRef} className="absolute inset-0" />
      {hover && (
        <div
          className="pointer-events-none absolute z-10 rounded-md border border-amber-400/50 bg-slate-950/95 px-2 py-1 text-[12px] shadow-lg"
          style={{ left: hover.x + 14, top: hover.y + 14 }}
        >
          <div className="num font-semibold text-amber-200">
            {hover.label}
            {hover.channel && <span className="font-normal text-slate-400"> · {hover.channel}</span>}
          </div>
          <div className="num text-slate-100">{hover.value}</div>
        </div>
      )}
      <button
        type="button"
        onClick={() => sceneRef.current?.resetView()}
        title={resetLabel}
        aria-label={resetLabel}
        className="absolute right-3 top-11 z-10 inline-flex h-8 w-8 items-center justify-center rounded-md border border-sky-400/25 bg-slate-950/70 text-slate-300 transition-colors hover:border-sky-400/60 hover:text-sky-200"
      >
        <LocateFixed className="h-4 w-4" />
      </button>
    </>
  );
}
