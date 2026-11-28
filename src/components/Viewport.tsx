import { useEffect, useRef } from 'react';
import { GridScene } from '../scene/GridScene';
import type { SceneSpec } from '../scene/types';

export function Viewport({ spec }: { spec: SceneSpec }) {
  const hostRef = useRef<HTMLDivElement>(null);
  const sceneRef = useRef<GridScene | null>(null);

  useEffect(() => {
    const host = hostRef.current;
    if (!host) return;
    let gs: GridScene | null = null;
    try {
      gs = new GridScene(host);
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
  }, [spec]);

  return <div ref={hostRef} className="absolute inset-0" />;
}
