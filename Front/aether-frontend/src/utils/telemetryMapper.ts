import type { DownlinkPacket, ClassDistributionItem } from '../services/api';

export interface EnrichedClassItem extends ClassDistributionItem {
  derivedFinalConfidence: number;
  derivedFinalLabel: string;
  derivedFinalStatus: string;
  derivedFinalDecision: string;
  derivedPriority: string | number;
}

export interface TelemetryMetrics {
  missionStatus: string;
  apid: string;
  mode: string;
  timestamp: string;
  overallAccuracy: number;
  totalProcessed: number;
  correctPredictions: number;
  incorrectPredictions: number;
  averageConfidence: number;
  downlinkSizeKb: number;
  imagerySavedMb: number;
  highestConfidenceClass: string;
  lowestConfidenceClass: string;
  uncertainPredictions: number;
  results: EnrichedClassItem[];
  rawPacket: DownlinkPacket | null;
}

export function mapTelemetryData(packet: DownlinkPacket | null): TelemetryMetrics {
  if (!packet) {
    return {
      missionStatus: 'No telemetry available',
      apid: '—',
      mode: '—',
      timestamp: '—',
      overallAccuracy: 0,
      totalProcessed: 0,
      correctPredictions: 0,
      incorrectPredictions: 0,
      averageConfidence: 0,
      downlinkSizeKb: 0,
      imagerySavedMb: 0,
      highestConfidenceClass: '—',
      lowestConfidenceClass: '—',
      uncertainPredictions: 0,
      results: [],
      rawPacket: null,
    };
  }

  // ─── Source: top-level results[] array (real JSON structure) ─────────────
  // Fallback: analytics.class_distribution object values (legacy path)
  const rawResults: ClassDistributionItem[] =
    Array.isArray(packet.results) && packet.results.length > 0
      ? packet.results
      : Object.values(packet.analytics?.class_distribution ?? {});

  const total = rawResults.length;

  let correct = 0;
  let incorrect = 0;
  let totalConfidence = 0;
  let uncertain = 0;
  let maxConf = -1;
  let minConf = 2;
  let maxClass = '—';
  let minClass = '—';

  const enrichedResults: EnrichedClassItem[] = rawResults.map(item => {
    if (item.is_correct === true) correct++;
    else if (item.is_correct === false) incorrect++;

    // Prefer final.confidence → calibrated.confidence → original.confidence
    const conf =
      item.final?.confidence ??
      item.calibrated?.confidence ??
      item.original?.confidence ??
      0;

    const label =
      item.final?.label ??
      item.calibrated?.label ??
      item.original?.label ??
      'Unknown';

    const status =
      item.final?.status ??
      item.calibrated?.status ??
      (item.is_correct === true ? 'Verified' : item.is_correct === false ? 'Needs Review' : 'Unknown');

    let decision =
      item.final?.decision ??
      item.calibrated?.decision;
    if (!decision) {
      if (conf >= 0.80) decision = 'Auto-approved';
      else if (conf >= 0.60) decision = 'Review recommended';
      else decision = 'Uncertain';
    }

    let priority: string | number | undefined = item.final?.priority;
    if (priority === undefined) {
      if (conf < 0.60) priority = 'High';
      else if (conf < 0.80) priority = 'Medium';
      else priority = 'Low';
    }

    totalConfidence += conf;

    if (
      status.toLowerCase().includes('uncertain') ||
      decision.toLowerCase().includes('uncertain') ||
      decision === 'REVIEW'
    ) {
      uncertain++;
    }

    if (conf > maxConf) { maxConf = conf; maxClass = label; }
    if (conf < minConf && conf > 0) { minConf = conf; minClass = label; }

    return {
      ...item,
      derivedFinalConfidence: conf,
      derivedFinalLabel: label,
      derivedFinalStatus: status,
      derivedFinalDecision: decision,
      derivedPriority: priority,
    };
  });

  const avgConf = total > 0 ? totalConfidence / total : 0;
  const accuracy =
    packet.analytics?.overall_accuracy ??
    (total > 0 ? correct / total : 0);

  // Downlink size: use real field, fallback to JSON byte size
  const estimatedKb = Number((JSON.stringify(packet).length / 1024).toFixed(2));
  const dlKb = packet.downlink_size_kb || estimatedKb;
  const savedMb = packet.imagery_size_mb_saved || (total * 5.0);

  return {
    missionStatus: 'Data Downlink Secure',
    apid: packet.apid ? `0x${packet.apid.toString(16).toUpperCase()}` : '—',
    mode: packet.mode || '—',
    timestamp: packet.timestamp || '—',
    overallAccuracy: accuracy,
    totalProcessed: total,
    correctPredictions: correct,
    incorrectPredictions: incorrect,
    averageConfidence: avgConf,
    downlinkSizeKb: dlKb,
    imagerySavedMb: savedMb,
    highestConfidenceClass:
      maxClass !== '—' ? `${maxClass} (${(maxConf * 100).toFixed(1)}%)` : '—',
    lowestConfidenceClass:
      minClass !== '—' ? `${minClass} (${(minConf * 100).toFixed(1)}%)` : '—',
    uncertainPredictions: uncertain,
    results: enrichedResults,
    rawPacket: packet,
  };
}
