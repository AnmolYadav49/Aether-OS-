import { useEffect, useState } from 'react';
import { useMissionContext } from '../context/MissionContext';
import type { DownlinkPacket } from '../services/api';
import { mapTelemetryData } from '../utils/telemetryMapper';
import TifPreviewViewer from '../components/TifPreviewViewer';
import AuditPanel from '../components/AuditPanel';

// ─── Debug info tracked during fetch ──────────────────────────────────────────
interface FetchDebug {
  source: string;
  success: boolean;
  httpStatus: number | null;
  topLevelKeys: string[];
  hasResults: boolean;
  resultsCount: number;
  hasClassDistribution: boolean;
  lastError: string | null;
}

// ─── Dual-fetch: backend first, static file fallback ─────────────────────────
async function loadTelemetry(): Promise<{ data: DownlinkPacket; debug: FetchDebug }> {
  const debug: FetchDebug = {
    source: '',
    success: false,
    httpStatus: null,
    topLevelKeys: [],
    hasResults: false,
    resultsCount: 0,
    hasClassDistribution: false,
    lastError: null,
  };

  // Try backend first
  try {
    const apiBase = (import.meta.env.VITE_API_BASE_URL as string | undefined) || 'http://localhost:8000';
    const res = await fetch(`${apiBase}/results`, { cache: 'no-store' });
    debug.source = `GET ${apiBase}/results`;
    debug.httpStatus = res.status;
    if (res.ok) {
      const json: DownlinkPacket = await res.json();
      debug.topLevelKeys = Object.keys(json);
      debug.hasResults = Array.isArray(json.results) && json.results.length > 0;
      debug.resultsCount = json.results?.length ?? 0;
      debug.hasClassDistribution = !!(json.analytics?.class_distribution && Object.keys(json.analytics.class_distribution).length > 0);
      debug.success = true;
      console.log('REAL TELEMETRY LOADED (backend):', debug.topLevelKeys);
      console.log('results[] count:', debug.resultsCount);
      return { data: json, debug };
    }
    debug.lastError = `Backend returned ${res.status}`;
  } catch (e) {
    debug.lastError = (e as Error).message;
    debug.source = 'backend — unreachable';
  }

  // Static file fallback
  try {
    const res = await fetch('/data/eurosat_downlink.json', { cache: 'no-store' });
    debug.source = 'static /data/eurosat_downlink.json';
    debug.httpStatus = res.status;
    if (res.ok) {
      const json: DownlinkPacket = await res.json();
      debug.topLevelKeys = Object.keys(json);
      debug.hasResults = Array.isArray(json.results) && json.results.length > 0;
      debug.resultsCount = json.results?.length ?? 0;
      debug.hasClassDistribution = !!(json.analytics?.class_distribution && Object.keys(json.analytics.class_distribution).length > 0);
      debug.success = true;
      console.log('REAL TELEMETRY LOADED (static file):', debug.topLevelKeys);
      console.log('results[] count:', debug.resultsCount);
      return { data: json, debug };
    }
    debug.lastError = `Static file returned ${res.status}`;
  } catch (e) {
    debug.lastError = `Both sources failed. Last: ${(e as Error).message}`;
  }

  throw new Error(debug.lastError ?? 'All telemetry sources failed');
}

// ─── Component ────────────────────────────────────────────────────────────────
export default function TelemetryOutput() {
  const { latestTelemetryResult, setLatestTelemetryResult } = useMissionContext();

  const [loading, setLoading]     = useState(!latestTelemetryResult);
  const [fetchErr, setFetchErr]   = useState<string | null>(null);
  const [debug, setDebug]         = useState<FetchDebug | null>(null);
  const [zipDownloading, setZipDownloading] = useState(false);
  const [zipErr, setZipErr]       = useState<string | null>(null);

  useEffect(() => {
    setLoading(true);
    loadTelemetry()
      .then(({ data, debug: d }) => {
        setLatestTelemetryResult(data);
        setDebug(d);
        setFetchErr(null);
      })
      .catch(e => {
        setFetchErr((e as Error).message);
        setDebug(prev => prev ? { ...prev, lastError: (e as Error).message } : null);
      })
      .finally(() => setLoading(false));
  }, []);

  const rawData = latestTelemetryResult;
  const metrics = mapTelemetryData(rawData);

  // ─── Loading ───────────────────────────────────────────────────────────────
  if (loading) {
    return (
      <div className="flex flex-col items-center justify-center min-h-[60vh] gap-4">
        <span className="material-symbols-outlined text-4xl text-primary-container animate-spin" style={{ animationDuration: '1.5s' }}>refresh</span>
        <p className="text-on-surface-variant text-sm">Fetching telemetry data…</p>
      </div>
    );
  }

  // ─── Error state (with debug) ──────────────────────────────────────────────
  if (fetchErr && !rawData) {
    return (
      <div className="max-w-3xl mx-auto mt-8">
        <div className="glass-panel p-6 mb-4 border border-error/20">
          <p className="text-error font-semibold mb-1">Telemetry fetch failed</p>
          <p className="text-on-surface-variant text-sm">{fetchErr}</p>
        </div>
        <DebugPanel debug={debug} fetchErr={fetchErr} />
        <p className="text-outline text-sm mt-4">
          Make sure the Python backend is running:{' '}
          <code className="bg-white/5 px-1 py-0.5 rounded text-xs">python -m uvicorn backend_main:app --port 8000</code>
        </p>
      </div>
    );
  }

  // ─── No data ───────────────────────────────────────────────────────────────
  if (!rawData) {
    return (
      <div className="max-w-3xl mx-auto mt-8">
        <div className="glass-panel p-10 text-center">
          <span className="material-symbols-outlined text-5xl text-outline/40 block mb-4">satellite_alt</span>
          <p className="text-on-surface-variant">No telemetry available. Run the pipeline first.</p>
        </div>
        <DebugPanel debug={debug} fetchErr={fetchErr} />
      </div>
    );
  }

  // ─── Main view ─────────────────────────────────────────────────────────────
  return (
    <div className="animate-slide-up max-w-5xl mx-auto pb-12">

      {/* Debug panel — always visible until confirmed working */}
      <DebugPanel debug={debug} fetchErr={fetchErr} />

      {/* ── Hero download panel ─────────────────────────────────────────── */}
      <div className="glass-panel p-6 mb-5 border border-primary/20" style={{ boxShadow: 'inset 0 1px 0 rgba(255,255,255,0.14), 0 20px 60px rgba(0,0,0,0.28)' }}>
        {/* Title row */}
        <div className="flex flex-col sm:flex-row sm:items-start sm:justify-between gap-4 mb-5">
          <div>
            <div className="flex items-center gap-2 mb-1">
              <span className="material-symbols-outlined text-primary-container text-[18px]">verified</span>
              <h2 className="text-base font-semibold text-on-surface">Optimized Downlink Package Ready</h2>
            </div>
            <p className="text-on-surface-variant text-xs leading-relaxed max-w-lg">
              Download the filtered and confidence-sorted image package produced by the orbital inference model.
            </p>
          </div>

          {/* Primary download button — downloads ZIP of sorted images */}
          <div className="flex flex-col items-end gap-2 flex-shrink-0">
            <button
              onClick={async () => {
                setZipErr(null);
                setZipDownloading(true);
                const apiBase = (import.meta.env.VITE_API_BASE_URL as string | undefined) || 'http://localhost:8000';
                try {
                  const res = await fetch(`${apiBase}/download-sorted-images`, { cache: 'no-store' });
                  if (!res.ok) {
                    const body = await res.json().catch(() => ({ detail: `HTTP ${res.status}` }));
                    throw new Error(body.detail ?? `Request failed: ${res.status}`);
                  }
                  const blob = await res.blob();
                  const url  = URL.createObjectURL(blob);
                  const a    = document.createElement('a');
                  a.href     = url;
                  a.download = 'sorted_images.zip';
                  a.click();
                  URL.revokeObjectURL(url);
                } catch (e) {
                  setZipErr((e as Error).message);
                } finally {
                  setZipDownloading(false);
                }
              }}
              disabled={zipDownloading}
              className="flex-shrink-0 flex items-center gap-2 bg-primary text-white font-semibold px-5 py-2.5 rounded-xl text-sm hover:bg-primary/90 transition-all duration-200 disabled:opacity-60 disabled:cursor-not-allowed self-start"
            >
              {zipDownloading
                ? <span className="material-symbols-outlined text-[16px] animate-spin">refresh</span>
                : <span className="material-symbols-outlined text-[16px]">folder_zip</span>
              }
              {zipDownloading ? 'Preparing sorted images…' : 'Download Sorted Images'}
            </button>
            {zipErr && (
              <p className="text-xs text-error max-w-xs text-right">{zipErr}</p>
            )}
          </div>
        </div>

        {/* Quick stats row */}
        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-3 mb-5">
          {[
            { label: 'Total Images',   value: rawData.total_images?.toString() ?? '—' },
            { label: 'Selected',       value: rawData.selected_images?.toString() ?? '—' },
            { label: 'Saved',          value: rawData.saved_percentage != null ? `${rawData.saved_percentage}%` : '—' },
            { label: 'Downlink Size',  value: rawData.downlink_size_kb > 0 ? `${rawData.downlink_size_kb} KB` : '—' },
            { label: 'Imagery Saved',  value: rawData.imagery_size_mb_saved > 0 ? `${rawData.imagery_size_mb_saved} MB` : '—' },
          ].map((stat, i) => (
            <div key={i} className="bg-white/4 rounded-xl px-4 py-3">
              <p className="label-muted mb-1">{stat.label}</p>
              <p className="text-on-surface font-semibold text-sm">{stat.value}</p>
            </div>
          ))}
        </div>

        {/* Algorithm badges */}
        <div className="flex flex-col sm:flex-row gap-3 mb-5">
          <div className="flex items-center gap-2 bg-primary-container/10 border border-primary-container/20 rounded-lg px-3.5 py-2">
            <span className="material-symbols-outlined text-primary-container text-[15px]">sort</span>
            <span className="text-xs font-medium text-primary-container">Sorted by original confidence from telemetry results.</span>
          </div>
          <div className="flex items-center gap-2 bg-white/4 border border-white/10 rounded-lg px-3.5 py-2">
            <span className="material-symbols-outlined text-outline text-[15px]">filter_alt</span>
            <span className="text-xs text-on-surface-variant">
              Invalid, blank, saturated, and duplicate frames removed before output generation.
            </span>
          </div>
        </div>

        {/* Top-5 sorted preview table */}
        {metrics.results.length > 0 && (
          <div>
            <p className="text-xs text-outline mb-2">Top {Math.min(5, metrics.results.length)} results by original confidence</p>
            <div className="overflow-x-auto rounded-xl border border-white/8">
              <table className="w-full text-xs">
                <thead>
                  <tr className="border-b border-white/8 bg-white/3 text-outline">
                    <th className="px-4 py-2 text-left font-medium">Rank</th>
                    <th className="px-4 py-2 text-left font-medium">Class</th>
                    <th className="px-4 py-2 text-left font-medium">Sample</th>
                    <th className="px-4 py-2 text-left font-medium">Orig Conf</th>
                    <th className="px-4 py-2 text-left font-medium">Final Label</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/4">
                  {metrics.results.slice(0, 5).map((item, i) => (
                    <tr key={i} className="hover:bg-white/4 transition-colors">
                      <td className="px-4 py-2 text-outline font-mono">{String(i + 1).padStart(3, '0')}</td>
                      <td className="px-4 py-2 text-on-surface font-medium">{item.class ?? '—'}</td>
                      <td className="px-4 py-2 text-on-surface-variant font-mono">{item.sample ?? '—'}</td>
                      <td className="px-4 py-2">
                        <span className={`font-semibold ${(item.original?.confidence ?? 0) >= 0.85 ? 'text-primary-container' : (item.original?.confidence ?? 0) >= 0.6 ? 'text-warning' : 'text-error'}`}>
                          {((item.original?.confidence ?? 0) * 100).toFixed(1)}%
                        </span>
                      </td>
                      <td className="px-4 py-2 text-on-surface-variant">{item.final?.label ?? item.derivedFinalLabel}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>

      {/* Header */}
      <div className="mb-6 flex items-start justify-between">
        <div>
          <h1 className="text-2xl font-semibold text-on-surface tracking-tight">Telemetry Output</h1>
          <p className="text-on-surface-variant text-sm mt-1">Full pipeline report · Global output stream</p>
        </div>
        <div className="text-right">
          <p className="label-muted">Mission Status</p>
          <p className="text-sm font-semibold text-primary-container mt-1">{metrics.missionStatus}</p>
        </div>
      </div>


      {/* ── Summary stat row ─────────────────────────────────────────────── */}
      <div className="glass-panel p-5 mb-5 grid grid-cols-2 md:grid-cols-4 gap-5">
        {[
          { label: 'APID',        value: rawData.apid?.toString() ?? '—' },
          { label: 'Mode',        value: rawData.mode ?? '—' },
          { label: 'Accuracy',    value: `${(metrics.overallAccuracy * 100).toFixed(1)}%` },
          { label: 'Timestamp',   value: rawData.timestamp ?? '—', small: true },
          { label: 'Total Images',    value: rawData.total_images?.toString() ?? '—' },
          { label: 'Selected',        value: rawData.selected_images?.toString() ?? '—' },
          { label: 'Saved %',         value: rawData.saved_percentage != null ? `${rawData.saved_percentage}%` : '—' },
          { label: 'Processing Time', value: rawData.processing_time_sec != null ? `${rawData.processing_time_sec}s` : '—', small: true },
        ].map((item, i) => (
          <div key={i} className="flex flex-col gap-1">
            <span className="label-muted">{item.label}</span>
            <span className={`${item.small ? 'text-sm' : 'text-lg'} font-semibold text-on-surface leading-tight truncate`}>
              {item.value}
            </span>
          </div>
        ))}
      </div>

      {/* ── KPI cards ────────────────────────────────────────────────────── */}
      <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-4 gap-4 mb-5">
        {[
          { label: 'Total Audited',   val: metrics.totalProcessed,                                                color: 'text-on-surface' },
          { label: 'Confirmed',       val: metrics.correctPredictions,                                            color: 'text-success' },
          { label: 'Anomalies',       val: metrics.incorrectPredictions,                                          color: 'text-error' },
          { label: 'Uncertain',       val: metrics.uncertainPredictions,                                          color: 'text-warning' },
          { label: 'Avg Confidence',  val: `${(metrics.averageConfidence * 100).toFixed(1)}%`,                    color: 'text-on-surface' },
          { label: 'Downlink',        val: rawData.downlink_size_kb > 0 ? `${rawData.downlink_size_kb} KB` : '—', color: 'text-on-surface-variant' },
          { label: 'Bandwidth Saved', val: rawData.imagery_size_mb_saved > 0 ? `${rawData.imagery_size_mb_saved} MB` : '—', color: 'text-on-surface-variant' },
          { label: 'Top Class',       val: metrics.highestConfidenceClass,                                        color: 'text-success' },
        ].map((kpi, i) => (
          <div key={i} className="glass-panel hover-lift p-5 flex flex-col gap-1">
            <p className="label-muted">{kpi.label}</p>
            <p className={`text-lg font-semibold leading-tight ${kpi.color} truncate`}>{kpi.val}</p>
          </div>
        ))}
      </div>

      {/* ── Results cards ────────────────────────────────────────────────── */}
      <div className="mb-8">
        <h2 className="section-title mb-4">
          Prediction Results
          <span className="text-outline font-normal text-sm ml-2">({metrics.results.length} items)</span>
        </h2>

        {metrics.results.length === 0 ? (
          <div className="glass-panel p-10 text-center">
            <p className="text-on-surface-variant text-sm">No results in payload.</p>
          </div>
        ) : (
          <div className="flex flex-col gap-3">
            {metrics.results.map((item, idx) => {
              const conf = item.derivedFinalConfidence;
              const confBarColor = conf > 0.85 ? 'bg-primary-container' : conf > 0.5 ? 'bg-warning' : 'bg-error';
              const isCorrectColor = item.is_correct === true ? 'text-success' : item.is_correct === false ? 'text-error' : 'text-outline';

              return (
                <div key={idx} className="glass-panel p-5">
                  {/* Row header */}
                  <div className="flex items-center justify-between mb-4 pb-3 border-b border-white/6">
                    <div className="flex items-center gap-3">
                      <span className="text-outline text-xs font-mono">#{idx + 1}</span>
                      <span className="font-semibold text-on-surface">{item.sample ?? `Tile ${idx + 1}`}</span>
                      {item.class && (
                        <span className="text-xs text-outline bg-white/5 px-2 py-0.5 rounded-md">{item.class}</span>
                      )}
                    </div>
                    <span className={`text-xs font-semibold ${isCorrectColor}`}>
                      {item.is_correct === true ? 'Verified' : item.is_correct === false ? 'Failed' : 'Unverified'}
                    </span>
                  </div>

                  {/* Fields grid */}
                  <div className="grid grid-cols-2 md:grid-cols-4 gap-4 mb-4">
                    <div>
                      <p className="label-muted mb-0.5">Original Label</p>
                      <p className="text-sm text-on-surface font-medium">{item.original?.label ?? '—'}</p>
                      <p className="text-xs text-outline">{((item.original?.confidence ?? 0) * 100).toFixed(1)}% conf</p>
                    </div>
                    <div>
                      <p className="label-muted mb-0.5">Final Label</p>
                      <p className="text-sm text-on-surface font-medium">{item.final?.label ?? '—'}</p>
                      <p className="text-xs text-outline">{((item.final?.confidence ?? 0) * 100).toFixed(1)}% conf</p>
                    </div>
                    <div>
                      <p className="label-muted mb-0.5">Decision</p>
                      <p className={`text-sm font-medium ${item.derivedFinalDecision.includes('SEND') ? 'text-primary-container' : 'text-on-surface-variant'}`}>
                        {item.derivedFinalDecision}
                      </p>
                      <p className="text-xs text-outline">{item.derivedFinalStatus}</p>
                    </div>
                    <div>
                      <p className="label-muted mb-0.5">Priority</p>
                      <p className="text-sm text-on-surface font-medium">
                        {item.final?.priority != null ? item.final.priority.toFixed(4) : item.derivedPriority}
                      </p>
                    </div>
                  </div>

                  {/* Confidence bar */}
                  <div className="mb-3">
                    <div className="flex justify-between text-xs mb-1">
                      <span className="text-outline">Final Confidence</span>
                      <span className="text-on-surface-variant">{(conf * 100).toFixed(1)}%</span>
                    </div>
                    <div className="w-full h-1 bg-white/6 rounded-full overflow-hidden">
                      <div className={`h-full rounded-full ${confBarColor}`} style={{ width: `${conf * 100}%` }} />
                    </div>
                  </div>

                  {/* Diagnostics */}
                  {item.diagnostics && (
                    <details className="group/diag border-t border-white/6 pt-3">
                      <summary className="flex items-center justify-between text-xs text-outline cursor-pointer select-none outline-none">
                        <span>Diagnostics</span>
                        <span className="material-symbols-outlined text-sm transition-transform duration-200 group-open/diag:rotate-180">expand_more</span>
                      </summary>
                      <div className="mt-3 grid grid-cols-2 md:grid-cols-3 gap-x-6 gap-y-2 text-xs font-mono">
                        {Object.entries(item.diagnostics).map(([k, v]) => (
                          <div key={k} className="flex justify-between gap-2">
                            <span className="text-outline truncate">{k}</span>
                            <span className="text-on-surface-variant">{String(v)}</span>
                          </div>
                        ))}
                      </div>
                    </details>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </div>

      {/* ── Sorted Image Preview ──────────────────────────────────────── */}
      {metrics.results.length > 0 && (
        <TifPreviewViewer results={metrics.results} />
      )}

      {/* ── System Verification Report ─────────────────────────────────── */}
      <AuditPanel />

      {/* ── Raw JSON viewer ─────────────────────────────────────────────── */}
      <div className="glass-panel overflow-hidden">
        <div className="px-5 py-4 border-b border-white/6 flex items-center justify-between">
          <div className="flex items-center gap-2">
            <span className="material-symbols-outlined text-primary-container text-[18px]">data_object</span>
            <h2 className="text-sm font-semibold text-on-surface">Raw Telemetry JSON</h2>
          </div>
          <a
            href={`data:text/json;charset=utf-8,${encodeURIComponent(JSON.stringify(rawData, null, 2))}`}
            download="eurosat_downlink.json"
            className="flex items-center gap-1.5 bg-primary text-white text-xs font-semibold px-4 py-2 rounded-lg hover:bg-primary/90 transition-colors"
          >
            <span className="material-symbols-outlined text-[14px]">download</span>
            Download
          </a>
        </div>
        <div className="p-5 max-h-[480px] overflow-y-auto bg-black/15">
          <pre className="text-xs text-on-surface-variant font-mono whitespace-pre-wrap leading-relaxed select-all">
            {JSON.stringify(rawData, null, 2)}
          </pre>
        </div>
      </div>
    </div>
  );
}

// ─── Debug panel component (shown at top while diagnosing) ────────────────────
function DebugPanel({ debug, fetchErr }: { debug: FetchDebug | null; fetchErr: string | null }) {
  const clr = (v: boolean) => v ? 'text-success' : 'text-error';
  return (
    <div className="mb-6 p-4 rounded-xl border border-white/10 bg-black/20 text-xs font-mono">
      <p className="text-warning font-semibold mb-2 not-font-mono font-sans">Telemetry Debug</p>
      <div className="grid grid-cols-1 sm:grid-cols-2 gap-1 text-outline">
        <span>Fetch source: <span className="text-on-surface-variant">{debug?.source || '—'}</span></span>
        <span>Fetch success: <span className={clr(debug?.success ?? false)}>{String(debug?.success ?? false)}</span></span>
        <span>HTTP status: <span className="text-on-surface-variant">{debug?.httpStatus ?? '—'}</span></span>
        <span>Has results[]: <span className={clr(debug?.hasResults ?? false)}>{String(debug?.hasResults ?? false)}</span></span>
        <span>Results count: <span className="text-on-surface-variant">{debug?.resultsCount ?? 0}</span></span>
        <span>Has class_distribution: <span className={clr(debug?.hasClassDistribution ?? false)}>{String(debug?.hasClassDistribution ?? false)}</span></span>
        <span className="sm:col-span-2">Top-level keys: <span className="text-on-surface-variant">{debug?.topLevelKeys.join(', ') || '—'}</span></span>
        {(fetchErr || debug?.lastError) && (
          <span className="sm:col-span-2">Last error: <span className="text-error">{fetchErr || debug?.lastError}</span></span>
        )}
      </div>
    </div>
  );
}
