import { useState, useCallback } from 'react';

// ─── Types ────────────────────────────────────────────────────────────────────
interface AuditIssue {
  type: string;
  description: string;
  impact: 'HIGH' | 'MEDIUM' | 'LOW';
  sample?: string;
  class?: string;
}

interface AuditReport {
  audit_timestamp: string;
  total_results_audited: number;
  layer_validation: 'PASS' | 'FAIL';
  cross_layer_consistency: 'PASS' | 'FAIL';
  confidence_health: 'GOOD' | 'WARNING' | 'BAD';
  distribution_health: 'GOOD' | 'WARNING' | 'BAD';
  uncertainty_handling: 'CORRECT' | 'INCORRECT';
  rarity_logic: 'VALID' | 'INVALID';
  priority_logic: 'VALID' | 'INVALID';
  bias_status: 'BALANCED' | 'BIASED';
  temporal_stability: 'STABLE' | 'UNSTABLE';
  safety_status: 'SAFE' | 'UNSAFE';
  class_distribution: Record<string, number>;
  issue_summary: { total: number; high: number; medium: number; low: number };
  critical_issues: AuditIssue[];
  final_verdict: 'PASS' | 'PARTIAL' | 'FAIL';
}

const API_BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined) || 'http://localhost:8000';

// ─── Status badge helpers ──────────────────────────────────────────────────────
function PassBadge({ v, passVal }: { v: string; passVal?: string }) {
  const good = passVal ? v === passVal : ['PASS', 'GOOD', 'CORRECT', 'VALID', 'BALANCED', 'STABLE', 'SAFE'].includes(v);
  const warn = ['WARNING', 'PARTIAL'].includes(v);
  return (
    <span className={`text-xs font-semibold px-2 py-0.5 rounded-md ${
      good ? 'bg-success/10 text-success' :
      warn ? 'bg-warning/10 text-warning' :
      'bg-error/10 text-error'
    }`}>{v}</span>
  );
}

function VerdictBanner({ verdict }: { verdict: 'PASS' | 'PARTIAL' | 'FAIL' }) {
  const cfg = {
    PASS:    { icon: 'verified',       color: 'text-success',  bg: 'bg-success/8 border-success/20',   label: 'System Verified — All Checks Passed' },
    PARTIAL: { icon: 'warning',        color: 'text-warning',  bg: 'bg-warning/8 border-warning/20',   label: 'Partial Pass — Non-Critical Issues Found' },
    FAIL:    { icon: 'dangerous',      color: 'text-error',    bg: 'bg-error/8 border-error/20',       label: 'Verification Failed — Critical Issues Detected' },
  }[verdict];
  return (
    <div className={`flex items-center gap-3 rounded-xl border px-5 py-4 ${cfg.bg}`}>
      <span className={`material-symbols-outlined text-2xl ${cfg.color}`}>{cfg.icon}</span>
      <div>
        <p className={`font-semibold ${cfg.color}`}>{verdict}</p>
        <p className="text-xs text-on-surface-variant">{cfg.label}</p>
      </div>
    </div>
  );
}

// ─── Main component ────────────────────────────────────────────────────────────
export default function AuditPanel() {
  const [report, setReport]     = useState<AuditReport | null>(null);
  const [running, setRunning]   = useState(false);
  const [loading, setLoading]   = useState(false);
  const [error, setError]       = useState<string | null>(null);
  const [expanded, setExpanded] = useState(false);

  const runAudit = useCallback(async () => {
    setRunning(true);
    setError(null);
    try {
      const res = await fetch(`${API_BASE}/run-audit`, { method: 'POST', cache: 'no-store' });
      if (!res.ok) {
        const b = await res.json().catch(() => ({ detail: `HTTP ${res.status}` }));
        throw new Error(typeof b.detail === 'string' ? b.detail : b.detail?.message ?? `HTTP ${res.status}`);
      }
      const data: AuditReport = await res.json();
      setReport(data);
    } catch (e) { setError((e as Error).message); }
    finally { setRunning(false); }
  }, []);

  const loadExisting = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await fetch(`${API_BASE}/audit-report`, { cache: 'no-store' });
      if (!res.ok) {
        const b = await res.json().catch(() => ({ detail: `HTTP ${res.status}` }));
        throw new Error(typeof b.detail === 'string' ? b.detail : b.detail?.message ?? `HTTP ${res.status}`);
      }
      setReport(await res.json());
    } catch (e) { setError((e as Error).message); }
    finally { setLoading(false); }
  }, []);

  const impactColor = (impact: string) =>
    impact === 'HIGH' ? 'text-error border-error/30 bg-error/5' :
    impact === 'MEDIUM' ? 'text-warning border-warning/30 bg-warning/5' :
    'text-outline border-white/10 bg-white/3';

  const checks: { key: keyof AuditReport; label: string }[] = [
    { key: 'layer_validation',        label: 'Layer Validation' },
    { key: 'cross_layer_consistency', label: 'Cross-Layer Consistency' },
    { key: 'confidence_health',       label: 'Confidence Health' },
    { key: 'distribution_health',     label: 'Distribution Health' },
    { key: 'uncertainty_handling',    label: 'Uncertainty Handling' },
    { key: 'rarity_logic',            label: 'Rarity Logic' },
    { key: 'priority_logic',          label: 'Priority Logic' },
    { key: 'bias_status',             label: 'Bias / Fairness' },
    { key: 'temporal_stability',      label: 'Temporal Stability' },
    { key: 'safety_status',           label: 'Safety' },
  ];

  return (
    <div className="mb-8">
      {/* ── Section header ─────────────────────────────────────────────── */}
      <div className="flex items-center justify-between mb-4">
        <div className="flex items-center gap-2">
          <span className="material-symbols-outlined text-primary-container text-[18px]">security</span>
          <h2 className="section-title">System Verification Report</h2>
        </div>
        <div className="flex items-center gap-2">
          {report && (
            <a
              href={`data:text/json;charset=utf-8,${encodeURIComponent(JSON.stringify(report, null, 2))}`}
              download="system_audit_report.json"
              className="flex items-center gap-1.5 bg-white/5 border border-white/10 text-on-surface-variant text-xs font-medium px-3.5 py-2 rounded-lg hover:bg-white/10 transition-colors"
            >
              <span className="material-symbols-outlined text-[14px]">download</span>
              Download Audit Report
            </a>
          )}
          {report && (
            <button
              onClick={loadExisting}
              disabled={loading}
              className="text-xs text-outline px-3 py-2 rounded-lg hover:bg-white/5 transition-colors"
            >
              Refresh
            </button>
          )}
          <button
            onClick={runAudit}
            disabled={running}
            className="flex items-center gap-2 bg-primary text-white font-semibold px-4 py-2 rounded-xl text-xs hover:bg-primary/90 transition-all disabled:opacity-50"
          >
            {running
              ? <span className="material-symbols-outlined text-[14px] animate-spin">refresh</span>
              : <span className="material-symbols-outlined text-[14px]">verified_user</span>
            }
            {running ? 'Running Audit…' : 'Run Audit'}
          </button>
        </div>
      </div>

      {/* ── Error ──────────────────────────────────────────────────────── */}
      {error && (
        <div className="glass-panel p-4 mb-4 border border-error/20 bg-error/5">
          <p className="text-error text-sm whitespace-pre-wrap">{error}</p>
        </div>
      )}

      {/* ── Empty state ────────────────────────────────────────────────── */}
      {!report && !error && (
        <div className="glass-panel p-8 text-center">
          <span className="material-symbols-outlined text-4xl text-outline/30 block mb-3">security</span>
          <p className="text-on-surface-variant text-sm mb-3">Run the pipeline first, then click "Run Audit" to verify the system.</p>
          <button onClick={loadExisting} disabled={loading} className="text-xs text-primary-container underline underline-offset-2">
            {loading ? 'Loading…' : 'Load existing report'}
          </button>
        </div>
      )}

      {/* ── Report ─────────────────────────────────────────────────────── */}
      {report && (
        <div className="glass-panel overflow-hidden">
          {/* Verdict banner */}
          <div className="p-5 border-b border-white/6">
            <VerdictBanner verdict={report.final_verdict} />
            <div className="flex items-center gap-4 mt-3 text-xs text-outline">
              <span>{report.total_results_audited} results audited</span>
              <span>·</span>
              <span>{report.issue_summary.total} issues ({report.issue_summary.high} high, {report.issue_summary.medium} medium, {report.issue_summary.low} low)</span>
              <span>·</span>
              <span>{new Date(report.audit_timestamp).toLocaleString()}</span>
            </div>
          </div>

          {/* Check grid */}
          <div className="p-5 grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-3 border-b border-white/6">
            {checks.map(({ key, label }) => (
              <div key={key} className="bg-white/4 rounded-xl px-3 py-2.5">
                <p className="label-muted text-xs mb-1">{label}</p>
                <PassBadge v={String(report[key])} />
              </div>
            ))}
          </div>

          {/* Class distribution */}
          {Object.keys(report.class_distribution).length > 0 && (
            <div className="px-5 py-4 border-b border-white/6">
              <p className="label-muted text-xs mb-2">Final Label Distribution</p>
              <div className="flex flex-wrap gap-2">
                {Object.entries(report.class_distribution).map(([cls, count]) => {
                  const pct = count / report.total_results_audited;
                  return (
                    <span key={cls} className={`text-xs px-2.5 py-1 rounded-lg border ${pct > 0.4 ? 'border-warning/30 bg-warning/5 text-warning' : 'border-white/10 bg-white/4 text-on-surface-variant'}`}>
                      {cls}: {count} ({(pct * 100).toFixed(0)}%)
                    </span>
                  );
                })}
              </div>
            </div>
          )}

          {/* Issues */}
          {report.critical_issues.length > 0 && (
            <div className="px-5 py-4">
              <button
                onClick={() => setExpanded(e => !e)}
                className="flex items-center gap-2 text-sm font-medium text-on-surface-variant mb-3 hover:text-on-surface transition-colors outline-none"
              >
                <span className="material-symbols-outlined text-[16px] transition-transform duration-200" style={{ transform: expanded ? 'rotate(180deg)' : 'none' }}>expand_more</span>
                {expanded ? 'Hide' : 'Show'} Issues ({report.critical_issues.length})
              </button>
              {expanded && (
                <div className="flex flex-col gap-2">
                  {report.critical_issues.map((iss, i) => (
                    <div key={i} className={`rounded-xl border px-4 py-3 ${impactColor(iss.impact)}`}>
                      <div className="flex items-start justify-between gap-2 mb-1">
                        <span className="text-xs font-mono font-semibold">{iss.type}</span>
                        <span className={`text-xs font-bold shrink-0 ${iss.impact === 'HIGH' ? 'text-error' : iss.impact === 'MEDIUM' ? 'text-warning' : 'text-outline'}`}>
                          {iss.impact}
                        </span>
                      </div>
                      <p className="text-xs text-on-surface-variant">{iss.description}</p>
                      {(iss.class || iss.sample) && (
                        <p className="text-xs text-outline mt-1 font-mono">
                          {iss.class && <span>{iss.class}</span>}
                          {iss.class && iss.sample && <span> · </span>}
                          {iss.sample && iss.sample !== 'N/A' && <span>{iss.sample}</span>}
                        </p>
                      )}
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}

          {report.critical_issues.length === 0 && (
            <div className="px-5 py-4 flex items-center gap-2 text-success text-sm">
              <span className="material-symbols-outlined text-[16px]">check_circle</span>
              No issues detected across all checks.
            </div>
          )}
        </div>
      )}
    </div>
  );
}
