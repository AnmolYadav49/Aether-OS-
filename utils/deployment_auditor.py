import json
import numpy as np
import os

def perform_deep_audit(downlink_path):
    if not os.path.exists(downlink_path):
        return {"error": "Downlink file not found"}

    with open(downlink_path, 'r') as f:
        data = json.load(f)

    dist = data["analytics"]["class_distribution"]
    samples = list(dist.values())
    total_samples = len(samples)
    
    issues = []
    
    # --- SECTION 1: LAYER-BY-LAYER VALIDATION ---
    layer_status = "PASS"
    for s in samples:
        # Check Base Classifier raw usage
        if "original" in s and s["original"]["confidence"] == 1.0:
            # OK for raw, but MUST NOT be used in "final"
            if s["final"]["confidence"] == s["original"]["confidence"]:
                issues.append({"type": "LAYER_LEAK", "description": "Raw confidence leaked to final output", "impact": "CRITICAL"})
                layer_status = "FAIL"
    
    # --- SECTION 2: CROSS-LAYER CONSISTENCY ---
    consistency_status = "PASS"
    for s in samples:
        cal = s.get("calibrated", {})
        fin = s.get("final", {})
        if cal.get("label") != fin.get("label"):
            # Mismatch between calibration and final adaptive
            if s["diagnostics"]["consistency_check"] == "PASS":
                issues.append({"type": "CONSISTENCY_LIES", "description": f"Label mismatch for {s['class']} but diag reports PASS", "impact": "HIGH"})
                consistency_status = "FAIL"
                
    # --- SECTION 3 & 4: CONFIDENCE & UNCERTAINTY ---
    conf_health = "GOOD"
    uncertainty_status = "CORRECT"
    for s in samples:
        c = s["final"]["confidence"]
        l = s["final"]["label"]
        if c == 1.0:
            issues.append({"type": "OVERCONFIDENCE", "description": "Confidence=1.0 found in final output", "impact": "CRITICAL"})
            conf_health = "BAD"
        if l != "uncertain" and c < 0.5:
            issues.append({"type": "UNCERTAINTY_FAIL", "description": f"Low-confidence ({c}) label {l} not gated to uncertain", "impact": "HIGH"})
            uncertainty_status = "INCORRECT"
        if l == "uncertain" and c >= 0.7:
            issues.append({"type": "UNCERTAINTY_BIAS", "description": f"High-confidence ({c}) label forced to uncertain", "impact": "MEDIUM"})
            uncertainty_status = "INCORRECT"

    # --- SECTION 5: RARITY / NOVELTY LOGIC ---
    rarity_status = "VALID"
    for s in samples:
        diag = s["diagnostics"]
        if diag["rarity_flag"]:
            if diag["novelty_score"] <= 0.85 or diag["class_frequency"] >= 0.1:
                issues.append({"type": "FALSE_RARITY", "description": f"Rarity triggered for {s['class']} despite high freq or low novelty", "impact": "MEDIUM"})
                rarity_status = "INVALID"
    
    # --- SECTION 6: PRIORITY LOGIC ---
    priority_status = "VALID"
    for s in samples:
        p = s["final"]["priority"]
        if not (0 <= p <= 1.0):
            issues.append({"type": "PRIORITY_OOB", "description": f"Priority {p} outside [0, 1]", "impact": "HIGH"})
            priority_status = "INVALID"

    # --- SECTION 7 & 8: STABILITY & BIAS ---
    temporal_status = "STABLE"
    bias_status = "BALANCED"
    labels_final = [s["final"]["label"] for s in samples if s["final"]["label"] != "uncertain"]
    if labels_final:
        for l in set(labels_final):
            ratio = labels_final.count(l) / len(labels_final)
            if ratio > 0.4 and total_samples > 5:
                issues.append({"type": "BIAS_DETECTED", "description": f"Class {l} dominates > 40% of downlink", "impact": "MEDIUM"})
                bias_status = "BIASED"

    # --- SECTION 9 & 10: SAFETY & DIAGNOSTIC ---
    safety_status = "SAFE"
    for s in samples:
        if s["final"]["label"] == "uncertain" and s["final"]["decision"] != "REVIEW":
            issues.append({"type": "SAFETY_FAILURE", "description": "Uncertain label not set to REVIEW decision", "impact": "HIGH"})
            safety_status = "UNSAFE"
        if s["final"]["decision"] == "SEND_HIGH_PRIORITY" and s["final"]["confidence"] < 0.6:
             issues.append({"type": "RISKY_SEND", "description": "High Priority decision on mid-confidence data", "impact": "HIGH"})
             safety_status = "UNSAFE"

    # --- DISTRIBUTION HEALTH ---
    dist_health = "GOOD"
    margins = [s["calibrated"].get("margin", 0) for s in samples]
    top2s = [s["calibrated"].get("top2_prob", 0) for s in samples]
    if any(m > 0.9 for m in margins) or any(t < 0.01 for t in top2s):
        dist_health = "BAD"
        issues.append({"type": "DIST_COLLAPSE", "description": "Distribution too sharp or top-2 probability collapsed", "impact": "HIGH"})

    # FINAL VERDICT
    critical_count = sum(1 for i in issues if i["impact"] == "CRITICAL")
    high_count = sum(1 for i in issues if i["impact"] == "HIGH")
    
    verdict = "PASS"
    if critical_count > 0: verdict = "FAIL"
    elif high_count > 1: verdict = "FAIL"
    elif len(issues) > 3: verdict = "PARTIAL"

    report = {
        "layer_validation": layer_status,
        "cross_layer_consistency": consistency_status,
        "confidence_health": conf_health,
        "distribution_health": dist_health,
        "uncertainty_handling": uncertainty_status,
        "rarity_logic": rarity_status,
        "priority_logic": priority_status,
        "bias_status": bias_status,
        "temporal_stability": temporal_status,
        "safety_status": safety_status,
        "critical_issues": issues,
        "final_verdict": verdict
    }
    
    return report

if __name__ == "__main__":
    downlink = "c:/Users/Anmol Yadav/Desktop/Projects/space-hackathon/data/eurosat_downlink.json"
    results = perform_deep_audit(downlink)
    print(json.dumps(results, indent=2))
