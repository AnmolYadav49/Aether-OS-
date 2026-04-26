import { useState, useCallback, useRef, useEffect } from 'react';
import type { EnrichedClassItem } from '../utils/telemetryMapper';

interface TifPreviewViewerProps {
  results: EnrichedClassItem[];
}

const API_BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined) || 'http://localhost:8000';

export default function TifPreviewViewer({ results }: TifPreviewViewerProps) {
  const [selected, setSelected]     = useState<{ item: EnrichedClassItem; rank: number } | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [loading, setLoading]       = useState(false);
  const [imgErr, setImgErr]         = useState<string | null>(null);
  const prevUrlRef = useRef<string | null>(null);

  // Cleanup old blob URLs
  useEffect(() => {
    return () => {
      if (prevUrlRef.current) URL.revokeObjectURL(prevUrlRef.current);
    };
  }, []);

  const loadPreview = useCallback(async (item: EnrichedClassItem, rank: number) => {
    setSelected({ item, rank });
    setImgErr(null);
    setLoading(true);
    setPreviewUrl(null);
    if (prevUrlRef.current) { URL.revokeObjectURL(prevUrlRef.current); prevUrlRef.current = null; }

    try {
      const className = encodeURIComponent(item.class ?? '');
      const sample    = encodeURIComponent(item.sample ?? '');
      const res = await fetch(`${API_BASE}/preview-image?class_name=${className}&sample=${sample}`, { cache: 'no-store' });
      if (!res.ok) {
        let errMsg = `HTTP ${res.status}`;
        try {
          const body = await res.json();
          if (typeof body.detail === 'string') {
            errMsg = body.detail;
          } else if (body.detail?.message) {
            errMsg = body.detail.message;
            if (body.detail.attempted_paths?.length) {
              errMsg += '\n\nTried:\n' + body.detail.attempted_paths.join('\n');
            }
            if (body.detail.stored_dataset_path) {
              errMsg += `\n\nStored dataset path: ${body.detail.stored_dataset_path}`;
            }
          }
        } catch {/* use status */}
        throw new Error(errMsg);
      }
      const blob = await res.blob();
      const url  = URL.createObjectURL(blob);
      prevUrlRef.current = url;
      setPreviewUrl(url);
    } catch (e) {
      setImgErr((e as Error).message);
    } finally {
      setLoading(false);
    }
  }, []);

  if (results.length === 0) return null;

  const s = selected?.item;
  const rank = selected?.rank ?? 0;
  const origConf = s?.original?.confidence ?? 0;
  const finalConf = s?.final?.confidence ?? s?.derivedFinalConfidence ?? 0;

  return (
    <div className="mb-8">
      <div className="flex items-center gap-2 mb-4">
        <span className="material-symbols-outlined text-primary-container text-[18px]">satellite_alt</span>
        <h2 className="section-title">Sorted Image Preview</h2>
        <span className="text-outline font-normal text-sm ml-1">({results.length} results)</span>
      </div>

      <div className="flex flex-col xl:flex-row gap-4">

        {/* ── Results list (left on desktop, top on mobile) ─────────────── */}
        <div className="xl:w-80 shrink-0">
          <div className="glass-panel overflow-hidden">
            <div className="px-4 py-3 border-b border-white/6">
              <p className="text-xs text-outline">Click a row to preview</p>
            </div>
            <div className="max-h-[480px] overflow-y-auto divide-y divide-white/4">
              {results.map((item, i) => {
                const conf = item.original?.confidence ?? 0;
                const isSelected = selected?.rank === i + 1;
                return (
                  <button
                    key={i}
                    onClick={() => loadPreview(item, i + 1)}
                    className={`w-full text-left px-4 py-3 transition-colors duration-150 flex items-center gap-3 ${
                      isSelected ? 'bg-primary/15 border-l-2 border-primary' : 'hover:bg-white/5 border-l-2 border-transparent'
                    }`}
                  >
                    {/* Rank */}
                    <span className="text-outline font-mono text-xs w-7 shrink-0">{String(i + 1).padStart(3, '0')}</span>

                    {/* Info */}
                    <div className="flex-grow min-w-0">
                      <div className="flex items-center justify-between gap-1 mb-0.5">
                        <span className="text-on-surface text-xs font-medium truncate">{item.class ?? '—'}</span>
                        <span className={`text-xs font-semibold shrink-0 ${
                          item.is_correct === true ? 'text-success' : item.is_correct === false ? 'text-error' : 'text-outline'
                        }`}>
                          {item.is_correct === true ? '✓' : item.is_correct === false ? '✗' : '?'}
                        </span>
                      </div>
                      <div className="flex items-center gap-2">
                        <span className="text-outline text-xs truncate">{item.sample ?? '—'}</span>
                        <span className={`text-xs font-medium shrink-0 ${conf >= 0.85 ? 'text-primary-container' : conf >= 0.6 ? 'text-warning' : 'text-error'}`}>
                          {(conf * 100).toFixed(0)}%
                        </span>
                      </div>
                    </div>

                    {/* Preview icon */}
                    <span className={`material-symbols-outlined text-[16px] shrink-0 ${isSelected ? 'text-primary-container' : 'text-outline/40'}`}>
                      {isSelected ? 'image' : 'chevron_right'}
                    </span>
                  </button>
                );
              })}
            </div>
          </div>
        </div>

        {/* ── Preview panel (right) ─────────────────────────────────────── */}
        <div className="flex-grow">
          {!selected ? (
            <div className="glass-panel h-full min-h-[320px] flex flex-col items-center justify-center gap-3">
              <span className="material-symbols-outlined text-5xl text-outline/30">satellite_alt</span>
              <p className="text-on-surface-variant text-sm">Select a result to preview its satellite image</p>
            </div>
          ) : (
            <div className="glass-panel overflow-hidden h-full">
              {/* Viewer header */}
              <div className="px-5 py-3 border-b border-white/6 flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <span className="text-outline font-mono text-xs">#{String(rank).padStart(3,'0')}</span>
                  <span className="text-on-surface text-sm font-semibold">{s?.class}</span>
                  <span className="text-outline text-xs">·</span>
                  <span className="text-outline text-xs font-mono">{s?.sample}</span>
                </div>
                <span className={`text-xs font-semibold px-2 py-0.5 rounded-md ${
                  s?.is_correct === true ? 'bg-success/10 text-success' :
                  s?.is_correct === false ? 'bg-error/10 text-error' :
                  'bg-white/5 text-outline'
                }`}>
                  {s?.is_correct === true ? 'Verified' : s?.is_correct === false ? 'Incorrect' : 'Unknown'}
                </span>
              </div>

              {/* Side-by-side content */}
              <div className="flex flex-col md:flex-row gap-0">
                {/* Image panel */}
                <div className="md:w-64 lg:w-80 shrink-0 flex items-center justify-center bg-black/25 min-h-[256px] p-4">
                  {loading && (
                    <div className="flex flex-col items-center gap-3">
                      <span className="material-symbols-outlined text-3xl text-primary-container animate-spin" style={{ animationDuration: '1.5s' }}>refresh</span>
                      <p className="text-outline text-xs">Converting TIF…</p>
                    </div>
                  )}
                  {imgErr && (
                    <div className="text-center">
                      <span className="material-symbols-outlined text-3xl text-error/50 block mb-2">broken_image</span>
                      <p className="text-error text-xs max-w-[200px]">{imgErr}</p>
                    </div>
                  )}
                  {previewUrl && !loading && (
                    <img
                      src={previewUrl}
                      alt={`${s?.class} / ${s?.sample}`}
                      className="max-w-full max-h-[360px] rounded-lg object-contain"
                      style={{ imageRendering: 'pixelated' }}
                    />
                  )}
                </div>

                {/* Metadata panel */}
                <div className="flex-grow p-5 border-t md:border-t-0 md:border-l border-white/6">
                  <p className="label-muted mb-4 text-xs uppercase tracking-wider">Model Output</p>
                  <div className="grid grid-cols-2 gap-x-6 gap-y-4 text-sm">
                    {[
                      { label: 'Class',        value: s?.class },
                      { label: 'Sample',       value: s?.sample, mono: true },
                      { label: 'Orig Label',   value: s?.original?.label },
                      { label: 'Orig Conf',    value: `${(origConf * 100).toFixed(1)}%`, color: origConf >= 0.85 ? 'text-primary-container' : origConf >= 0.6 ? 'text-warning' : 'text-error' },
                      { label: 'Final Label',  value: s?.final?.label ?? s?.derivedFinalLabel },
                      { label: 'Final Conf',   value: `${(finalConf * 100).toFixed(1)}%`, color: finalConf >= 0.85 ? 'text-primary-container' : 'text-on-surface-variant' },
                      { label: 'Decision',     value: s?.derivedFinalDecision, color: s?.derivedFinalDecision?.includes('SEND') ? 'text-primary-container' : undefined },
                      { label: 'Status',       value: s?.derivedFinalStatus },
                      { label: 'Priority',     value: s?.final?.priority != null ? s.final.priority.toFixed(4) : String(s?.derivedPriority) },
                      { label: 'Correct',      value: s?.is_correct === true ? 'Yes ✓' : s?.is_correct === false ? 'No ✗' : '—', color: s?.is_correct === true ? 'text-success' : s?.is_correct === false ? 'text-error' : undefined },
                    ].map(({ label, value, color, mono }) => (
                      <div key={label}>
                        <p className="label-muted text-xs mb-0.5">{label}</p>
                        <p className={`text-sm font-medium truncate ${color ?? 'text-on-surface'} ${mono ? 'font-mono' : ''}`}>
                          {value ?? '—'}
                        </p>
                      </div>
                    ))}
                  </div>

                  {/* Diagnostics */}
                  {s?.diagnostics && (
                    <details className="mt-4 pt-4 border-t border-white/6 group/dg">
                      <summary className="text-xs text-outline cursor-pointer select-none flex items-center gap-1 outline-none">
                        Diagnostics
                        <span className="material-symbols-outlined text-sm transition-transform group-open/dg:rotate-180">expand_more</span>
                      </summary>
                      <div className="mt-2 grid grid-cols-2 gap-x-4 gap-y-1 text-xs font-mono">
                        {Object.entries(s.diagnostics).map(([k, v]) => (
                          <div key={k} className="flex justify-between gap-2">
                            <span className="text-outline truncate">{k}</span>
                            <span className="text-on-surface-variant">{String(v)}</span>
                          </div>
                        ))}
                      </div>
                    </details>
                  )}
                </div>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
