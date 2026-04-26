// ─── API types aligned to the REAL eurosat_downlink.json structure ───────────

export interface HealthResponse {
  status: string;
  model: string;
  analysis_state: string;
}

export interface RunAnalysisRequest {
  dataset_path?: string;
  model_path?: string;
  scaler_path?: string;
  experimental_mode?: boolean;
  adaptive_mode?: boolean;
}

export interface RunAnalysisResponse {
  message: string;
  status: string;
  packet?: DownlinkPacket;
  last_error?: string;
}

export interface Diagnostics {
  change_score?: number;
  novelty_score?: number;
  rarity_flag?: boolean;
  class_frequency?: number;
  consistency_check?: string;
  [key: string]: unknown;
}

/** One entry in the top-level "results" array of the JSON */
export interface ClassDistributionItem {
  class?: string;
  sample?: string;
  is_correct?: boolean;
  original: {
    label: string;
    confidence: number;
  };
  experimental?: {
    label: string;
    confidence: number;
    status?: string;
    flags?: string[];
  };
  final?: {
    label: string;
    confidence: number;
    decision: string;
    status: string;
    priority?: number;
  };
  calibrated?: {
    label: string;
    confidence: number;
    decision: string;
    status: string;
    margin?: number;
    top2_prob?: number;
    notes?: string;
  };
  diagnostics?: Diagnostics;
}

/** Matches the REAL top-level structure of eurosat_downlink.json */
export interface DownlinkPacket {
  apid: number;
  mode: string;
  timestamp: string;

  // Top-level fields in the real JSON
  total_images?: number;
  selected_images?: number;
  saved_percentage?: number;
  processing_time_sec?: number;
  downlink_size_kb: number;
  imagery_size_mb_saved: number;

  // The actual prediction array  — this is where all real data lives
  results?: ClassDistributionItem[];

  // Optional analytics block (may or may not be present)
  analytics?: {
    overall_accuracy?: number;
    class_distribution?: Record<string, ClassDistributionItem>;
  };
}

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000';

export const checkHealth = async (): Promise<HealthResponse> => {
  const res = await fetch(`${API_BASE_URL}/health`, { cache: 'no-store' });
  if (!res.ok) throw new Error('Backend Offline');
  return res.json();
};

export const runAnalysis = async (req: RunAnalysisRequest): Promise<RunAnalysisResponse> => {
  const res = await fetch(`${API_BASE_URL}/run-analysis`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(req),
  });
  if (!res.ok) throw new Error('Analysis Request Failed');
  return res.json();
};

export const fetchResults = async (): Promise<DownlinkPacket> => {
  const res = await fetch(`${API_BASE_URL}/results`, { cache: 'no-store' });
  if (!res.ok) throw new Error(`Results fetch failed: ${res.status}`);
  const json = await res.json();
  console.log('REAL TELEMETRY LOADED — keys:', Object.keys(json));
  console.log('results[] count:', (json.results ?? []).length);
  return json;
};

export const fetchSummary = async (): Promise<unknown> => {
  const res = await fetch(`${API_BASE_URL}/results/summary`, { cache: 'no-store' });
  if (!res.ok) throw new Error('Summary fetch failed');
  return res.json();
};
