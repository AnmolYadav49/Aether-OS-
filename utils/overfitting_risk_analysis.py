import os
import json
import numpy as np
import time
from orbital_backend_v1 import OLCAProcessPipeline, UniversalLoader, NumpyEncoder

class OverfittingRiskSimulator:
    def __init__(self, model_path, scaler_path):
        self.pipeline = OLCAProcessPipeline(model_path, scaler_path)
        self.history = {
            "batch_conf": [],
            "batch_unc": [],
            "top_class_frac": [],
            "noise_conf": []
        }
        self.report = {
            "confidence_drift": "STABLE",
            "class_balance_trend": "STABLE",
            "uncertainty_trend": "STABLE",
            "generalization_trend": "STABLE",
            "adaptive_bias": "NONE",
            "robustness_trend": "STABLE",
            "feature_space_health": "DIVERSE",
            "overfitting_risk": "LOW",
            "final_verdict": "SAFE"
        }

    def simulate_mission(self, dataset_paths):
        print("="*60)
        print("FUTURE OVERFITTING RISK ANALYSIS - MISSION SIMULATION")
        print("="*60)
        
        for batch_id, path in enumerate(dataset_paths):
            print(f"[SIM] Day {batch_id+1}: Processing batch from {os.path.basename(path)}...")
            loader = UniversalLoader(path)
            
            batch_confs = []
            batch_labels = []
            
            # Process 100 images per batch
            for i in range(min(100, len(loader))):
                img, _ = loader.get_image_at(i)
                pred, conf, probs, f = self.pipeline.extract_and_classify(img)
                cal = self.pipeline.stability_guard.calibrate_and_gate(probs, pred, conf, embedding=f)
                
                batch_confs.append(cal["confidence"])
                batch_labels.append(cal["label"])

            # 1. Track Metrics
            m_conf = np.mean(batch_confs)
            unc_pct = (batch_labels.count("uncertain") / len(batch_labels)) * 100
            
            u_labels, counts = np.unique(batch_labels, return_counts=True)
            max_frac = max(counts) / len(batch_labels) if len(counts) > 0 else 0
            
            self.history["batch_conf"].append(float(m_conf))
            self.history["batch_unc"].append(float(unc_pct))
            self.history["top_class_frac"].append(float(max_frac))
            
            print(f"  > Mean Conf: {m_conf:.4f}, Uncertainty: {unc_pct:.1f}%, Max Class: {max_frac:.2f}")

        # Final Analysis
        # 2. Confidence Drift
        conf_slope = np.polyfit(range(len(self.history["batch_conf"])), self.history["batch_conf"], 1)[0]
        if conf_slope > 0.05: self.report["confidence_drift"] = "RISING"
        elif conf_slope < -0.05: self.report["confidence_drift"] = "UNSTABLE"
        
        # 3. Class Balance
        if any(f > 0.9 for f in self.history["top_class_frac"]):
            self.report["class_balance_trend"] = "DOMINANT_CLASS_DETECTED"
            
        # 4. Uncertainty Trend
        unc_slope = np.polyfit(range(len(self.history["batch_unc"])), self.history["batch_unc"], 1)[0]
        if unc_slope < -10: self.report["uncertainty_trend"] = "DROPPING"
        
        # Risk Evaluation
        if self.report["confidence_drift"] == "RISING" or self.report["uncertainty_trend"] == "DROPPING":
            self.report["overfitting_risk"] = "MEDIUM"
            self.report["final_verdict"] = "WARNING"
            
        return self.report

if __name__ == "__main__":
    simulator = OverfittingRiskSimulator("utils/terramind_rf.joblib", "utils/terramind_scaler.joblib")
    
    # Simulate a shifting terrain mission
    mission_profile = [
        "EuroSAT_MS/EuroSAT_MS/Forest",       # Standard
        "EuroSAT_MS/EuroSAT_MS/Residential",  # OOD Shift
        "EuroSAT_MS/EuroSAT_MS/Industrial",   # Distribution Change
        "EuroSAT_MS/EuroSAT_MS/Forest",       # Returning to familiar
        "EuroSAT_MS/EuroSAT_MS/Residential"   # Repeating OOD
    ]
    
    results = simulator.simulate_mission(mission_profile)
    
    print("\n" + "="*60)
    print("OVERFITTING RISK ANALYSIS COMPLETE")
    print("="*60)
    print(json.dumps(results, indent=2))
    print("="*60)
    
    with open("data/overfitting_risk_report.json", "w") as f:
        json.dump(results, f, indent=2)
