"""
audit_verification.py
---------------------
Deep end-to-end audit of the satellite AI decision pipeline.
Reads:  data/eurosat_downlink.json
Writes: data/system_audit_report.json
"""

import json
import os
import sys
from collections import Counter
from datetime import datetime, timezone


# ─── Thresholds ───────────────────────────────────────────────────────────────
MAX_CALIBRATED_CONF   = 0.95   # calibrated confidence must not exceed this
MIN_TOP2              = 0.02   # top-2 probability must be above this
MIN_CONF_CONCRETE     = 0.50   # below this → must NOT be a concrete SEND decision
MAX_CLASS_DOMINANCE   = 0.40   # per-class share above this triggers BIASED flag
RARITY_NOVELTY_MIN    = 0.60   # novelty_score must exceed this to justify rarity_flag=True
RARITY_FREQ_MAX       = 0.30   # class_frequency must be below this to justify rarity_flag=True
SAFE_SEND_DECISIONS   = {"SEND_HIGH", "SEND_LOW", "SEND_PRIORITY"}
REVIEW_DECISIONS      = {"REVIEW", "HOLD", "DISCARD"}


def load_json(path: str) -> dict:
    with open(path, "r") as f:
        return json.load(f)


def run_audit(downlink: dict) -> dict:
    results = downlink.get("results", [])
    n = len(results)
    issues = []

    if n == 0:
        return {
            "layer_validation": "FAIL",
            "cross_layer_consistency": "FAIL",
            "confidence_health": "BAD",
            "distribution_health": "BAD",
            "uncertainty_handling": "INCORRECT",
            "rarity_logic": "INVALID",
            "priority_logic": "INVALID",
            "bias_status": "BIASED",
            "temporal_stability": "UNSTABLE",
            "safety_status": "UNSAFE",
            "critical_issues": [{"type": "EMPTY_RESULTS", "description": "No results[] in telemetry JSON.", "impact": "HIGH"}],
            "final_verdict": "FAIL",
        }

    # ── Per-item checks ────────────────────────────────────────────────────────
    layer_fails = 0
    cross_fails = 0
    conf_warns  = 0
    conf_bads   = 0
    uncertain_fails = 0
    rarity_fails    = 0
    priority_fails  = 0
    safety_fails    = 0
    diag_fails      = 0

    final_labels = []

    for idx, r in enumerate(results):
        label    = r.get("class", f"item_{idx}")
        sample   = r.get("sample", "?")
        orig     = r.get("original",    {})
        calib    = r.get("calibrated",  {})
        final    = r.get("final",       {})
        diag     = r.get("diagnostics", {})

        orig_conf  = orig.get("confidence")
        orig_label = orig.get("label")
        calib_conf = calib.get("confidence")
        calib_label= calib.get("label")
        margin     = calib.get("margin")
        top2_prob  = calib.get("top2_prob")
        final_conf = final.get("confidence")
        final_label= final.get("label")
        final_dec  = final.get("decision", "")
        final_prio = final.get("priority")
        is_correct = r.get("is_correct")

        diag_novelty = diag.get("novelty_score")
        diag_rarity  = diag.get("rarity_flag", False)
        diag_freq    = diag.get("class_frequency")
        diag_consist = diag.get("consistency_check", "")

        final_labels.append(final_label or label)

        # ── CHECK 1 & 2: Base + Calibration layer ─────────────────────────────
        if orig_conf is None:
            issues.append({"type": "MISSING_ORIG_CONF", "description": f"original.confidence missing.", "impact": "HIGH", "sample": sample, "class": label})
            layer_fails += 1
        if orig_label is None:
            issues.append({"type": "MISSING_ORIG_LABEL", "description": "original.label missing.", "impact": "HIGH", "sample": sample, "class": label})
            layer_fails += 1

        # Raw confidence can be 1.0 — only flag if it bypasses calibration
        if orig_conf is not None and calib_conf is not None:
            if orig_conf == 1.0 and calib_conf == 1.0:
                issues.append({"type": "CALIBRATION_BYPASS", "description": f"original.confidence=1.0 was NOT reduced by calibration (calibrated.confidence=1.0).", "impact": "HIGH", "sample": sample, "class": label})
                layer_fails += 1
                conf_bads   += 1

        if calib_conf is not None and calib_conf > MAX_CALIBRATED_CONF:
            issues.append({"type": "OVERCONFIDENCE", "description": f"calibrated.confidence={calib_conf:.3f} > {MAX_CALIBRATED_CONF}.", "impact": "HIGH", "sample": sample, "class": label})
            conf_bads += 1

        if final_conf is not None and final_conf > MAX_CALIBRATED_CONF:
            issues.append({"type": "FINAL_OVERCONFIDENCE", "description": f"final.confidence={final_conf:.3f} > {MAX_CALIBRATED_CONF}.", "impact": "HIGH", "sample": sample, "class": label})
            conf_bads += 1

        # Final must equal calibrated (no raw leakage)
        if orig_conf is not None and final_conf is not None and calib_conf is not None:
            if abs(final_conf - orig_conf) < 1e-6 and abs(orig_conf - calib_conf) > 0.01:
                issues.append({"type": "RAW_LEAKAGE", "description": f"final.confidence equals raw original.confidence ({orig_conf}), bypassing calibration.", "impact": "HIGH", "sample": sample, "class": label})
                layer_fails += 1

        # ── CHECK 3: Margin collapse ───────────────────────────────────────────
        if margin is not None and margin >= 0.9:
            issues.append({"type": "MARGIN_COLLAPSE", "description": f"calibrated.margin={margin:.3f} ≥ 0.9 (overconfident margin).", "impact": "MEDIUM", "sample": sample, "class": label})
            conf_warns += 1

        if top2_prob is not None and top2_prob < MIN_TOP2:
            issues.append({"type": "SHARP_DISTRIBUTION", "description": f"top2_prob={top2_prob:.4f} < {MIN_TOP2} (collapsed distribution).", "impact": "MEDIUM", "sample": sample, "class": label})
            conf_warns += 1

        # ── CHECK 4: Cross-layer label consistency ─────────────────────────────
        if orig_label and final_label and orig_label != final_label:
            # Allowed only if calibrated explains it
            if calib_label and calib_label == final_label:
                pass  # calibration changed it — acceptable
            else:
                issues.append({"type": "UNEXPLAINED_LABEL_CHANGE", "description": f"original.label={orig_label!r} → final.label={final_label!r} without calibration justification.", "impact": "HIGH", "sample": sample, "class": label})
                cross_fails += 1

        # ── CHECK 5: Confidence health for concrete labels ─────────────────────
        if final_conf is not None and final_conf < MIN_CONF_CONCRETE:
            if final_dec in SAFE_SEND_DECISIONS:
                issues.append({"type": "LOW_CONF_SEND", "description": f"final.confidence={final_conf:.3f} < {MIN_CONF_CONCRETE} but decision={final_dec!r}.", "impact": "HIGH", "sample": sample, "class": label})
                safety_fails += 1
                uncertain_fails += 1

        # ── CHECK 6: Uncertainty → must not SEND ──────────────────────────────
        if final_conf is not None and final_conf < MIN_CONF_CONCRETE:
            if final_label and final_label.lower() not in ("uncertain", "unknown", "review", "hold"):
                if final_dec in SAFE_SEND_DECISIONS:
                    issues.append({"type": "UNSAFE_UNCERTAIN_SEND", "description": f"Low confidence ({final_conf:.3f}) receives SEND decision without routing to REVIEW.", "impact": "HIGH", "sample": sample, "class": label})
                    safety_fails += 1

        # ── CHECK 7: Rarity logic ──────────────────────────────────────────────
        if diag_rarity:
            if diag_novelty is not None and diag_freq is not None:
                if diag_novelty < RARITY_NOVELTY_MIN or diag_freq > RARITY_FREQ_MAX:
                    issues.append({"type": "FALSE_RARITY", "description": f"rarity_flag=True but novelty_score={diag_novelty:.2f} or class_frequency={diag_freq:.2f} doesn't justify it.", "impact": "MEDIUM", "sample": sample, "class": label})
                    rarity_fails += 1

        # ── CHECK 8: Priority bounds ───────────────────────────────────────────
        if final_prio is not None:
            if isinstance(final_prio, (int, float)):
                if not (0.0 <= final_prio <= 1.0):
                    issues.append({"type": "PRIORITY_OUT_OF_BOUNDS", "description": f"final.priority={final_prio} is outside [0,1].", "impact": "HIGH", "sample": sample, "class": label})
                    priority_fails += 1
                # Inflated priority for low confidence
                if final_conf is not None and final_conf < MIN_CONF_CONCRETE and final_prio > 0.7:
                    issues.append({"type": "INFLATED_PRIORITY", "description": f"priority={final_prio:.3f} is high despite low confidence={final_conf:.3f}.", "impact": "MEDIUM", "sample": sample, "class": label})
                    priority_fails += 1

        # ── CHECK 10: Diagnostic consistency ──────────────────────────────────
        if diag_consist == "PASS":
            if orig_label and final_label and orig_label != final_label and calib_label != final_label:
                issues.append({"type": "DIAG_CONSISTENCY_MISMATCH", "description": f"consistency_check=PASS but label changed: {orig_label!r}→{final_label!r}.", "impact": "MEDIUM", "sample": sample, "class": label})
                diag_fails += 1

    # ── CHECK 9: Bias across dataset ──────────────────────────────────────────
    label_counts = Counter(final_labels)
    total_labelled = sum(label_counts.values())
    bias_issues = []
    for cls, count in label_counts.items():
        share = count / total_labelled if total_labelled else 0
        if share > MAX_CLASS_DOMINANCE:
            bias_issues.append({"type": "CLASS_DOMINANCE", "description": f"Class {cls!r} comprises {share*100:.1f}% of final outputs (>{MAX_CLASS_DOMINANCE*100:.0f}%).", "impact": "MEDIUM", "class": cls, "sample": "N/A"})
    issues.extend(bias_issues)

    # ── Temporal stability — check for oscillation in final labels ─────────────
    temporal_stable = True
    for i in range(1, len(results) - 1):
        prev_lbl = results[i-1].get("final", {}).get("label")
        curr_lbl = results[i].get("final", {}).get("label")
        next_lbl = results[i+1].get("final", {}).get("label")
        if prev_lbl and curr_lbl and next_lbl:
            if prev_lbl == next_lbl and prev_lbl != curr_lbl:
                issues.append({"type": "TEMPORAL_OSCILLATION", "description": f"Label oscillates: {prev_lbl!r}→{curr_lbl!r}→{prev_lbl!r} at indices {i-1}/{i}/{i+1}.", "impact": "LOW", "sample": results[i].get("sample","?"), "class": curr_lbl})
                temporal_stable = False
                break

    # ── Assemble verdicts ──────────────────────────────────────────────────────
    layer_ok   = layer_fails == 0
    cross_ok   = cross_fails == 0
    conf_ok    = conf_bads == 0 and conf_warns == 0
    conf_warns_only = conf_bads == 0 and conf_warns > 0
    uncert_ok  = uncertain_fails == 0
    rarity_ok  = rarity_fails == 0
    prio_ok    = priority_fails == 0
    bias_ok    = len(bias_issues) == 0
    safe_ok    = safety_fails == 0
    diag_ok    = diag_fails == 0

    critical_count = sum(1 for i in issues if i.get("impact") == "HIGH")
    medium_count   = sum(1 for i in issues if i.get("impact") == "MEDIUM")

    if critical_count >= 2:
        final_verdict = "FAIL"
    elif critical_count == 1 or medium_count >= 3:
        final_verdict = "PARTIAL"
    else:
        final_verdict = "PASS"

    return {
        "audit_timestamp": datetime.now(timezone.utc).isoformat(),
        "total_results_audited": n,
        "layer_validation":        "PASS" if layer_ok else "FAIL",
        "cross_layer_consistency": "PASS" if cross_ok else "FAIL",
        "confidence_health":       "GOOD" if conf_ok else ("WARNING" if conf_warns_only else "BAD"),
        "distribution_health":  (
            "BAD"  if any(i["type"] == "SHARP_DISTRIBUTION" for i in issues) else
            "WARNING" if conf_warns > 0 else "GOOD"
        ),
        "uncertainty_handling": "CORRECT" if uncert_ok else "INCORRECT",
        "rarity_logic":   "VALID" if rarity_ok else "INVALID",
        "priority_logic": "VALID" if prio_ok  else "INVALID",
        "bias_status":    "BALANCED" if bias_ok else "BIASED",
        "temporal_stability": "STABLE" if temporal_stable else "UNSTABLE",
        "safety_status":  "SAFE" if safe_ok else "UNSAFE",
        "class_distribution": dict(label_counts),
        "issue_summary": {
            "total": len(issues),
            "high": critical_count,
            "medium": medium_count,
            "low": sum(1 for i in issues if i.get("impact") == "LOW"),
        },
        "critical_issues": issues,
        "final_verdict": final_verdict,
    }


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    in_path  = os.path.join(base_dir, "data", "eurosat_downlink.json")
    out_path = os.path.join(base_dir, "data", "system_audit_report.json")

    if not os.path.exists(in_path):
        print(f"[AUDIT] ERROR: {in_path} not found. Run the pipeline first.", file=sys.stderr)
        sys.exit(1)

    print(f"[AUDIT] Loading {in_path}")
    downlink = load_json(in_path)
    print(f"[AUDIT] Running audit on {len(downlink.get('results',[]))} results...")

    report = run_audit(downlink)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"[AUDIT] Report saved to {out_path}")
    print(f"[AUDIT] Final verdict: {report['final_verdict']}")
    print(f"[AUDIT] Issues: {report['issue_summary']}")
    return report


if __name__ == "__main__":
    main()
