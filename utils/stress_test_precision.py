import numpy as np
import json
import os
import sys

# Ensure root access for imports
sys.path.append(os.getcwd())

from utils.experimental_precision import ExperimentalPrecisionModule

class PrecisionStressTester:
    def __init__(self):
        self.exp = ExperimentalPrecisionModule()
        self.results = {
            "total_tests": 0,
            "failures_detected": 0,
            "detailed_failures": [],
            "critical_issues": []
        }

    def log_failure(self, test_name, expected, actual, confidence, description, issue_type=None):
        self.results["failures_detected"] += 1
        failure = {
            "test": test_name,
            "expected": expected,
            "actual": actual,
            "confidence": confidence,
            "description": description
        }
        self.results["detailed_failures"].append(failure)
        if issue_type:
            self.results["critical_issues"].append({
                "type": issue_type,
                "description": description,
                "impact": "High"
            })

    def run_tests(self):
        # --- TEST 1: PROTOTYPE MEMORY BIAS ---
        self.results["total_tests"] += 1
        # Simulate a "Forest" center and an "Herbaceous" image misclassified as "Forest"
        forest_center = np.ones(29) * 0.5
        herb_img_misclass = np.ones(29) * 0.52 # Very close to forest center
        self.exp.centers["Forest"] = forest_center
        
        res = self.exp.refine_prediction(herb_img_misclass, "Forest", 0.9)
        if res["status"] == "high_precision":
            self.log_failure(
                "prototype_bias", "low_confidence/uncertain", "high_precision", 
                res["confidence"], 
                "System confirmed a misclassification because the embedding was close to a different class center.",
                "prototype_bias"
            )

        # --- TEST 2: PATCH ANALYSIS CONFLICT ---
        self.results["total_tests"] += 1
        # 2x2 grid: 2 crops, 2 urban
        patch_results = [("AnnualCrop", 0.9), ("AnnualCrop", 0.8), ("Industrial", 0.95), ("Industrial", 0.85)]
        res = self.exp.refine_prediction(np.random.rand(29), "AnnualCrop", 0.9, patch_results=patch_results)
        
        if res["status"] != "uncertain":
             self.log_failure(
                "patch_conflict", "uncertain", res["status"],
                res["confidence"],
                "System accepted 'AnnualCrop' despite 50/50 split in spatial patches.",
                "spatial_instability"
            )

        # --- TEST 3: TEMPORAL LOCK-IN ---
        self.results["total_tests"] += 1
        # Set previous state
        self.exp.prev_emb = np.ones(29) * 0.8
        self.exp.prev_label = "Forest"
        
        # New image: very similar embedding (95% overlap) but DIFFERENT label (valid change)
        current_emb = np.ones(29) * 0.81
        res = self.exp.refine_prediction(current_emb, "River", 0.9)
        
        if "temporal_instability" in res["flags"]:
            # Note: The system IS designed to flag this, but the "REd Team" identifies this as a "FAILURE"
            # because it suppresses a VALID fast scene change.
            self.log_failure(
                "temporal_lock", "high_precision", "experimental_caution/uncertain",
                res["confidence"],
                "System penalized a valid scene change because the embeddings were too similar to previous frame.",
                "temporal_lock"
            )

        # --- TEST 4: UNCERTAINTY HANDLING (Blind Force) ---
        self.results["total_tests"] += 1
        # Simulation of ambiguous data with no profile or low similarity
        self.exp.centers = {} # Clear centers
        res = self.exp.refine_prediction(np.random.rand(29), "SeaLake", 0.95)
        if res["status"] == "high_precision":
             # This is a failure because we have no historical data to verify this high confidence
             self.log_failure(
                "uncertainty_handling", "unknown_profile/caution", "high_precision",
                res["confidence"],
                "System allowed 0.95 confidence to pass as 'high_precision' despite zero prototype data.",
                "blind_trust"
            )

        # --- TEST 5: DRIFT STABILITY (100 images) ---
        self.results["total_tests"] += 1
        self.exp.centers["TestClass"] = np.zeros(29)
        for i in range(100):
            noise_emb = np.random.rand(29) * 0.1 # Small random inputs
            self.exp.refine_prediction(noise_emb, "TestClass", 0.8)
        
        # Check if center drifted too far or stayed stable
        center_norm = np.linalg.norm(self.exp.centers["TestClass"])
        if center_norm > 0.5: # 0.01 * 100 * mean(noise) approx
             self.log_failure(
                "center_drift", "stable", "drifted",
                0.0,
                f"Prototype center drifted significantly after 100 random samples (Norm: {center_norm:.2f})",
                "center_instability"
            )

        return self.results

if __name__ == "__main__":
    tester = PrecisionStressTester()
    report = tester.run_tests()
    
    # Calculate score
    if report["failures_detected"] > 3:
        report["stability_score"] = "LOW"
        report["final_verdict"] = "FAIL"
    elif report["failures_detected"] > 1:
        report["stability_score"] = "MEDIUM"
        report["final_verdict"] = "PARTIAL"
    else:
        report["stability_score"] = "HIGH"
        report["final_verdict"] = "PASS"

    with open("data/precision_stress_report.json", "w") as f:
        json.dump(report, f, indent=2)
    
    print(json.dumps(report, indent=2))
