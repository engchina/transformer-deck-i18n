import { Thermometer } from 'lucide-react';
import type { Dict } from '../i18n';
import type { HeatmapSpec, Telemetry as Tele, TopkSpec } from '../missions/missions';

interface Props {
  d: Dict;
  tele: Tele;
  temperature: number;
  onTemperature: (t: number) => void;
}

export function Telemetry({ d, tele, temperature, onTemperature }: Props) {
  return (
    <aside className="glass flex min-h-0 flex-col rounded-lg">
      <div className="hud-label flex items-center justify-between border-b border-sky-400/10 px-3 py-2">
        <span>{d.ui.telemetry}</span>
        {tele.shape && (
          <span
            className="num rounded border border-sky-400/30 bg-sky-500/10 px-1.5 py-0.5 text-[12px] normal-case tracking-normal text-sky-200"
            title={d.ui.shape}
          >
            {tele.shape.name} [{tele.shape.dims.join(', ')}]
          </span>
        )}
      </div>
      <div className="min-h-0 flex-1 space-y-3 overflow-y-auto p-3">
        {tele.realRun && (
          <p className="rounded-md border border-amber-400/30 bg-amber-400/10 px-2 py-1.5 text-[12px] text-amber-200">
            {d.ui.realRun}
          </p>
        )}
        {tele.code && (
          <section>
            <div className="hud-label mb-1">{d.ui.code}</div>
            <pre className="num whitespace-pre-wrap break-words rounded-md border border-sky-400/10 bg-black/40 p-2 text-[12.5px] leading-relaxed text-sky-100/90">
              {tele.code}
            </pre>
          </section>
        )}
        {tele.temperature && (
          <section>
            <label className="hud-label mb-1 flex items-center gap-1.5" htmlFor="temp">
              <Thermometer className="h-3.5 w-3.5 text-amber-300" aria-hidden />
              {d.ui.temperature}
              <span className="num ml-auto text-[12px] normal-case tracking-normal text-amber-300">
                T = {temperature.toFixed(2)}
              </span>
            </label>
            <input
              id="temp"
              type="range"
              min={0.1}
              max={3}
              step={0.05}
              value={temperature}
              onChange={(e) => onTemperature(Number(e.target.value))}
              className="w-full"
            />
            <p className="text-[12px] text-slate-400">{d.ui.temperatureHint}</p>
          </section>
        )}
        {tele.heatmap && <Heatmap d={d} h={tele.heatmap} />}
        {tele.topk && <TopK d={d} k={tele.topk} />}
      </div>
    </aside>
  );
}

function cellColor(v: number, max: number, kind: HeatmapSpec['kind']): string {
  if (!Number.isFinite(v)) return 'rgba(15,23,42,0.9)';
  if (kind === 'prob') return `rgba(251,191,36,${(0.08 + 0.85 * Math.min(1, v)).toFixed(3)})`;
  const a = 0.08 + 0.82 * Math.min(1, Math.abs(v) / (max || 1));
  return v >= 0 ? `rgba(56,189,248,${a.toFixed(3)})` : `rgba(251,113,133,${a.toFixed(3)})`;
}

function Heatmap({ d, h }: { d: Dict; h: HeatmapSpec }) {
  const nCols = h.m[0]?.length ?? 0;
  const showNums = nCols <= 8 && h.m.length <= 8;
  const showCols = nCols <= 8;
  let max = 0;
  for (const row of h.m) for (const v of row) if (Number.isFinite(v)) max = Math.max(max, Math.abs(v));
  return (
    <section>
      <div className="hud-label mb-1 flex justify-between">
        <span>{d.ui.heatmap}</span>
        <span className="normal-case tracking-normal text-slate-300">{h.title}</span>
      </div>
      <div className="overflow-x-auto">
        <table className="num w-full table-fixed border-separate border-spacing-[2px] text-[11.5px]">
          {showCols && (
            <thead>
              <tr>
                <th className="w-16" />
                {h.cols.map((c, j) => (
                  <th key={j} title={c} className="truncate font-normal text-slate-400">
                    {c}
                  </th>
                ))}
              </tr>
            </thead>
          )}
          <tbody>
            {h.m.map((row, i) => (
              <tr key={i}>
                <th className="w-16 truncate pr-1 text-right font-normal text-slate-400" title={h.rows[i]}>
                  {h.rows[i]}
                </th>
                {row.map((v, j) => (
                  <td
                    key={j}
                    title={`${h.rows[i]} · ${h.cols[j]}: ${Number.isFinite(v) ? v.toFixed(3) : '−∞'}`}
                    style={{ background: cellColor(v, max, h.kind) }}
                    className={`rounded-[2px] text-center ${showNums ? 'h-6' : nCols > 16 ? 'h-3' : 'h-4'} ${
                      Number.isFinite(v) ? 'text-slate-100' : 'text-slate-400'
                    }`}
                  >
                    {showNums ? (Number.isFinite(v) ? (h.kind === 'prob' ? v.toFixed(2) : v.toFixed(1)) : '−∞') : ''}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {!showCols && (
        <div className="mt-0.5 text-right text-[11.5px] text-slate-400">
          {h.m.length} × {nCols}
        </div>
      )}
    </section>
  );
}

function TopK({ d, k }: { d: Dict; k: TopkSpec }) {
  return (
    <section>
      <div className="hud-label mb-1 flex justify-between">
        <span>{d.ui.topk}</span>
        <span className="normal-case tracking-normal text-slate-300">{k.title}</span>
      </div>
      <ul className="space-y-1">
        {k.items.map((it, i) => (
          <li key={i} className="flex items-center gap-2 text-[13px]">
            <span className={`num w-24 shrink-0 truncate ${it.hot ? 'text-amber-300' : 'text-slate-300'}`}>{it.label}</span>
            <span className="relative h-2 flex-1 overflow-hidden rounded-sm bg-slate-800/80">
              <span
                className={`absolute inset-y-0 left-0 rounded-sm ${it.hot ? 'bg-amber-400/80' : 'bg-sky-400/70'}`}
                style={{ width: `${Math.round(it.bar * 100)}%` }}
              />
            </span>
            <span className="num w-16 shrink-0 text-right text-slate-200">{it.value}</span>
          </li>
        ))}
      </ul>
    </section>
  );
}
