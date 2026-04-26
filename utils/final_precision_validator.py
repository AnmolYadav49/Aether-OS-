import numpy as np
import json
import os
import sys

# Add root to path
sys.path.append(os.getcwd())

from utils.experimental_precision import ExperimentalPrecisionModule

class PostFixValidator:
    def __init__(self):
        self.exp = ExperimentalPrecisionModule()
        self.report = {
            "total_tests": 0,
            "failures_detected": 0,
            "critical_issues": [],
            "detailed_results": []
        }

    def assert_test(self, name, condition, description, fail_type=None):
        self.report["total_tests"] += 1
        status = "PASS" if condition else "FAIL"
        if not condition:
            self.report["failures_detected"] += 1
            if fail_type:
                self.report["critical_issues"].append({
                    "type": fail_type,
                    "description": description,
                    "impact": "HIGH"
                })
        self.report["detailed_results"].append({
            "test": name,
            "status": status,
            "description": description
        })
        return condition

    def run_validation(self):
        print("[POST-FIX] Running Strict Validation Suite...")

        # --- TEST 1: PROTOTYPE LABEL PRESERVATION ---
        # Majority center: All ones. Input: slightly different, label: Barren
        self.exp.centers["Crops"] = np.ones(29)
        self.exp.centers["Barren"] = np.zeros(29)
        
        # Input that is MUCH closer to Crops (sim 0.99) but labeled Barren
        minority_sample = np.ones(29) * 0.98 
        res = self.exp.refine_prediction(minority_sample, "Barren", 0.9)
        
        self.assert_test(
            "label_preservation",
            res["label"] == "Barren",
            "Ensures prototype similarity NEVER overrides the original label.",
            "prototype_override"
        )

        # --- TEST 2: TEMPORAL LOCK REMOVAL (SOFT CHANGE) ---
        # Sequence: Scene changes but textures are similar
        prev_emb = np.ones(29) * 0.5
        self.exp.prev_emb = prev_emb
        self.exp.prev_label = "Forest"
        
        # New image: Very similar texture (sim 0.98) but new label Urban (valid change)
        new_emb = np.ones(29) * 0.51
        res = self.exp.refine_prediction(new_emb, "Urban", 0.9)
        
        # Result should ALLOW label change (Urban) but maybe lower confidence
        self.assert_test(
            "temporal_lock_removal",
            res["label"] == "Urban",
            "Ensures system allows immediate label change even under high texture similarity.",
            "temporal_lock"
        )
        
        self.assert_test(
            "temporal_soft_penalty",
            res["status"] == "low_confidence",
            "Ensures temporal instability triggers a soft confidence penalty without blocking.",
            "temporal_miss"
        )

        # --- TEST 3: RAPID CHANGE BYPASS (Corrected) ---
        # Large delta (1-cosine > 0.25)
        # Use two vectors that are distinct (e.g. eye vectors)
        e1 = np.zeros(29)
        e1[0] = 1.0
        e2 = np.zeros(29)
        e2[1] = 1.0
        
        self.exp.prev_emb = e1
        self.exp.prev_label = "Urban"
        res = self.exp.refine_prediction(e2, "Water", 1.0)
        
        # Sim for orthogonal vectors is 0, so delta = 1.0 > 0.25
        self.assert_test(
            "rapid_change_bypass",
            "rapid_change_accepted" in res["flags"] and res["status"] == "high_confidence",
            "Ensures massive scene changes skip temporal penalties to avoid lag.",
            "transition_lag"
        )

        # --- TEST 4: PATCH DISAGREEMENT SAFETY ---
        # 50/50 split in patches
        patches = [("Urban", 0.9), ("Urban", 0.8), ("Forest", 0.9), ("Forest", 1.0)]
        res = self.exp.refine_prediction(np.random.rand(29), "Urban", 0.8, patch_results=patches)
        
        self.assert_test(
            "patch_discord_handling",
            res["status"] == "uncertain",
            "Ensures high spatial disagreement (disagreement_ratio > 0.4) forces uncertain status.",
            "spatial_blindness"
        )

        # --- TEST 5: UNSEEN DATASET STABILITY (COLD START) ---
        self.exp.centers = {} # Fresh start
        res = self.exp.refine_prediction(np.random.rand(29), "UnknownClass", 0.9)
        self.assert_test(
            "cold_start_logic",
            res["status"] == "high_confidence" or res["status"] == "uncertain",
            "Ensures system handles unknown classes gracefully without crashing or bias.",
            "generalization_fail"
        )

        return self.report

if __name__ == "__main__":
    validator = PostFixValidator()
    results = validator.run_validation()
    
    # Verdict calculation
    if results["failures_detected"] == 0:
        results["generalization_score"] = "HIGH"
        results["stability_score"] = "HIGH"
        results["final_verdict"] = "PASS"
    elif results["failures_detected"] < 2:
        results["generalization_score"] = "MEDIUM"
        results["stability_score"] = "MEDIUM"
        results["final_verdict"] = "PARTIAL"
    else:
        results["generalization_score"] = "LOW"
        results["stability_score"] = "LOW"
        results["final_verdict"] = "FAIL"

    with open("data/post_fix_validation_report.json", "w") as f:
        json.dump(results, f, indent=2)

    print(json.dumps(results, indent=2))
