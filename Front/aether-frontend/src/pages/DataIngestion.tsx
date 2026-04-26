import { useState, useEffect } from 'react';
import { runAnalysis, checkHealth, fetchResults, type HealthResponse, type RunAnalysisRequest } from '../services/api';
import DataDropzone from '../components/DataDropzone';
import { useMissionContext } from '../context/MissionContext';

// ─── Helpers ──────────────────────────────────────────────────────────────────
function formatSize(bytes: number): string {
  if (bytes === 0) return '0 B';
  const units = ['B', 'KB', 'MB', 'GB'];
  const i = Math.floor(Math.log(bytes) / Math.log(1024));
  return `${parseFloat((bytes / Math.pow(1024, i)).toFixed(2))} ${units[i]}`;
}

function datasetName(files: { name: string; path?: string }[], pathOverride: string): string {
  if (pathOverride.trim()) {
    const parts = pathOverride.replace(/\\/g, '/').split('/').filter(Boolean);
    return parts[parts.length - 1] ?? pathOverride;
  }
  if (files.length === 0) return '—';
  if (files.length === 1) return files[0].name;
  // Folder upload: extract folder name from the first file's relative path
  const firstPath = files[0].path ?? files[0].name;
  const folder = firstPath.includes('/') ? firstPath.split('/')[0] : null;
  return folder ?? files[0].name;
}

export default function DataIngestion() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [message, setMessage] = useState('');
  const [msgType, setMsgType] = useState<'success' | 'error' | 'running'>('success');

  const {
    datasetPath, setDatasetPath,
    modelPath, setModelPath,
    scalerPath, setScalerPath,
    experimentalMode, setExperimentalMode,
    adaptiveMode, setAdaptiveMode,
    selectedFiles, setSelectedFiles,
    setLastRunStatus,
    setLatestTelemetryResult,
  } = useMissionContext();

  useEffect(() => {
    checkHealth().then(setHealth).catch(() => setHealth(null));
    const id = setInterval(() => checkHealth().then(setHealth).catch(() => null), 5000);
    return () => clearInterval(id);
  }, []);

  // ── 5×5 preview built purely from real file metadata ─────────────────────
  const PREVIEW_COLS = ['Name', 'Type', 'Size', 'Path'];
  const previewRows = selectedFiles.slice(0, 5).map(f => [
    f.name,
    f.type || (f.name.includes('.') ? f.name.split('.').pop()?.toUpperCase() ?? '—' : 'Folder'),
    formatSize(f.size),
    f.path ?? f.name,
  ]);
  // Pad to 5 rows if fewer files
  while (previewRows.length < 5 && previewRows.length < selectedFiles.length) {/* no-op */}

  const totalSize = selectedFiles.reduce((acc, f) => acc + f.size, 0);
  const dsName = datasetName(selectedFiles, datasetPath);

  // ── Classify network/backend errors into human-readable messages ────────
  function classifyError(err: unknown, httpStatus?: number): string {
    if (err instanceof TypeError && (err.message === 'Failed to fetch' || err.message.includes('NetworkError'))) {
      return 'Backend is not running. Start the Python server first:\n  python -m uvicorn backend_main:app --port 8000';
    }
    if (httpStatus === 400) return `Dataset path error: ${(err as Error).message}`;
    if (httpStatus === 404) return 'Endpoint not found — check backend is running the correct version.';
    if (httpStatus === 422) return 'Invalid request body sent to backend.';
    if (httpStatus === 500) return `Pipeline crashed: ${(err as Error).message}`;
    return (err as Error).message ?? 'Unknown error';
  }

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();

    // Need at least files selected OR a path typed — otherwise nothing to run
    if (!datasetPath && selectedFiles.length === 0) {
      setMessage('Please upload/select dataset files or type a dataset path in Advanced Options.');
      setMsgType('error');
      return;
    }

    setSubmitting(true);
    setMessage('Checking backend…');
    setMsgType('running');

    // ── Step 1: Pre-flight health check ─────────────────────────────────
    try {
      await checkHealth();
    } catch {
      setMessage('Backend is not running. Start the Python server first:\n  python -m uvicorn backend_main:app --port 8000');
      setMsgType('error');
      setLastRunStatus('Backend Offline');
      setSubmitting(false);
      return;
    }

    // ── Step 2: Send run-analysis request ────────────────────────────────
    // If no path is typed, send undefined so the backend uses its default dataset path
    setMessage('Starting pipeline…');
    const req: RunAnalysisRequest = {
      dataset_path: datasetPath || undefined,
      model_path: modelPath || undefined,
      scaler_path: scalerPath || undefined,
      experimental_mode: experimentalMode,
      adaptive_mode: adaptiveMode,
    };

    console.log('[RUN-PIPELINE] POST /run-analysis →', req);

    try {
      const res = await runAnalysis(req);
      console.log('[RUN-PIPELINE] Response:', res);

      if (res.status === 'success') {
        setMessage('Pipeline complete. Fetching results…');
        setMsgType('running');
        setLastRunStatus('Complete');

        // ── Step 3: Fetch and cache the generated telemetry ─────────────
        try {
          const packet = await fetchResults();
          setLatestTelemetryResult(packet);
          setMessage('Pipeline complete. Results loaded — navigate to Telemetry Output.');
          setMsgType('success');
        } catch {
          setMessage('Pipeline ran successfully. Navigate to Telemetry Output to view results.');
          setMsgType('success');
        }
      } else {
        const errMsg = res.last_error || res.message || 'Pipeline failed.';
        setMessage(errMsg);
        setMsgType('error');
        setLastRunStatus('Failed');
      }
    } catch (err) {
      const msg = classifyError(err);
      console.error('[RUN-PIPELINE] Error:', err);
      setMessage(msg);
      setMsgType('error');
      setLastRunStatus('Error');
    } finally {
      setSubmitting(false);
    }
  };

  const isRunning = health?.analysis_state === 'running' || submitting;
  const canRun    = !isRunning && (selectedFiles.length > 0 || datasetPath.trim().length > 0);

  return (
    <div className="animate-slide-up max-w-3xl mx-auto">

      {/* ── Page header ──────────────────────────────────────────────────── */}
      <div className="mb-8">
        <h1 className="text-2xl font-semibold text-on-surface tracking-tight">Data Ingestion</h1>
        <p className="text-on-surface-variant text-sm mt-1">Upload your dataset to run the inference pipeline</p>
      </div>

      <form onSubmit={handleSubmit} className="flex flex-col gap-5">

        {/* ── Upload area ─────────────────────────────────────────────── */}
        <div className="glass-panel p-6">
          <DataDropzone
            onFilesSelected={setSelectedFiles}
            onClear={() => { setSelectedFiles([]); setMessage(''); }}
            selectedFiles={selectedFiles}
          />
        </div>

        {/* ── Dataset summary (only if files loaded or path typed) ───── */}
        {(selectedFiles.length > 0 || datasetPath.trim()) && (
          <div className="glass-panel p-5 flex flex-col gap-4">
            <h2 className="section-title">Dataset Summary</h2>

            <div className="grid grid-cols-2 gap-4">
              <div>
                <p className="label-muted mb-1">Dataset Name</p>
                <p className="text-on-surface font-semibold truncate">{dsName}</p>
              </div>
              <div>
                <p className="label-muted mb-1">Total Size</p>
                <p className="text-on-surface font-semibold">
                  {selectedFiles.length > 0 ? formatSize(totalSize) : '—'}
                </p>
              </div>
              <div>
                <p className="label-muted mb-1">Files Selected</p>
                <p className="text-on-surface font-semibold">{selectedFiles.length || '—'}</p>
              </div>
              <div>
                <p className="label-muted mb-1">Backend</p>
                <p className={`font-semibold text-sm ${health?.status === 'online' ? 'text-success' : 'text-outline'}`}>
                  {health?.status === 'online' ? 'Online' : 'Offline'}
                </p>
              </div>
            </div>

            {/* ── 5×5 file metadata preview ───────────────────────── */}
            {selectedFiles.length > 0 && (
              <div className="mt-2">
                <p className="label-muted mb-3">
                  File Preview
                  <span className="text-outline ml-1 font-normal">
                    (first {Math.min(5, selectedFiles.length)} of {selectedFiles.length})
                  </span>
                </p>
                <div className="overflow-x-auto rounded-xl border border-white/8">
                  <table className="w-full text-xs">
                    <thead>
                      <tr className="border-b border-white/8 bg-white/3">
                        {PREVIEW_COLS.map(col => (
                          <th key={col} className="px-4 py-2.5 text-left text-outline font-medium">{col}</th>
                        ))}
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-white/4">
                      {previewRows.map((row, i) => (
                        <tr key={i} className="hover:bg-white/4 transition-colors">
                          {row.map((cell, j) => (
                            <td
                              key={j}
                              className={`px-4 py-2.5 ${j === 0 ? 'text-on-surface font-medium' : 'text-on-surface-variant'} truncate max-w-[200px]`}
                              title={cell}
                            >
                              {cell}
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </div>
        )}

        {/* ── Overrides (collapsible) ─────────────────────────────────── */}
        <details className="glass-panel overflow-hidden">
          <summary className="px-5 py-4 text-sm font-medium text-on-surface-variant cursor-pointer select-none hover:text-on-surface transition-colors flex items-center justify-between outline-none">
            <span>Advanced Options</span>
            <span className="material-symbols-outlined text-sm text-outline transition-transform duration-200">expand_more</span>
          </summary>
          <div className="px-5 pb-5 flex flex-col gap-4 border-t border-white/6 pt-4">
            <div>
              <label className="label-muted block mb-1.5">Backend Dataset Path Override</label>
              <input
                type="text"
                value={datasetPath}
                onChange={e => setDatasetPath(e.target.value)}
                className="w-full bg-white/5 border border-white/10 rounded-xl px-4 py-2.5 text-sm text-on-surface placeholder:text-outline focus:outline-none focus:border-primary-container/60 transition-colors"
                placeholder="e.g. C:/Data/EuroSAT_MS"
              />
            </div>
            <div className="grid grid-cols-2 gap-4">
              <div>
                <label className="label-muted block mb-1.5">Model Path (.joblib)</label>
                <input
                  type="text"
                  value={modelPath}
                  onChange={e => setModelPath(e.target.value)}
                  className="w-full bg-white/5 border border-white/10 rounded-xl px-4 py-2.5 text-sm text-on-surface placeholder:text-outline focus:outline-none focus:border-primary-container/60 transition-colors"
                  placeholder="Default"
                />
              </div>
              <div>
                <label className="label-muted block mb-1.5">Scaler Path (.joblib)</label>
                <input
                  type="text"
                  value={scalerPath}
                  onChange={e => setScalerPath(e.target.value)}
                  className="w-full bg-white/5 border border-white/10 rounded-xl px-4 py-2.5 text-sm text-on-surface placeholder:text-outline focus:outline-none focus:border-primary-container/60 transition-colors"
                  placeholder="Default"
                />
              </div>
            </div>
            <div className="flex gap-6">
              {[
                { label: 'Experimental Mode', val: experimentalMode, set: setExperimentalMode },
                { label: 'Adaptive Logic',    val: adaptiveMode,     set: setAdaptiveMode },
              ].map(t => (
                <label key={t.label} className="flex items-center gap-2.5 cursor-pointer select-none">
                  <input
                    type="checkbox"
                    checked={t.val}
                    onChange={() => t.set(!t.val)}
                    className="w-4 h-4 rounded border-white/20 bg-white/5 accent-primary"
                  />
                  <span className="text-sm text-on-surface-variant">{t.label}</span>
                </label>
              ))}
            </div>
          </div>
        </details>

        {/* ── Status message ────────────────────────────────────────────── */}
        {message && (
          <div className={`px-5 py-3.5 rounded-xl border text-sm ${
            msgType === 'success' ? 'bg-success/8 border-success/20 text-success' :
            msgType === 'error'   ? 'bg-error/8 border-error/20 text-error' :
            'bg-primary-container/8 border-primary-container/20 text-primary-container'
          }`}>
            {message}
          </div>
        )}

        {/* ── Run button ────────────────────────────────────────────────── */}
        <div className="flex justify-end">
          <button
            type="submit"
            disabled={!canRun}
            className="bg-primary text-white font-semibold px-8 py-2.5 rounded-xl text-sm hover:bg-primary/90 transition-all duration-200 disabled:opacity-40 disabled:cursor-not-allowed flex items-center gap-2"
          >
            {isRunning && (
              <span className="material-symbols-outlined text-[16px] animate-spin">refresh</span>
            )}
            {isRunning ? 'Processing…' : 'Run Pipeline'}
          </button>
        </div>

      </form>
    </div>
  );
}
