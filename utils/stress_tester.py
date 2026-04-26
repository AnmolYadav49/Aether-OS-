import numpy as np
import os
import json
import joblib
import sys

# Add root to path for imports
sys.path.append(os.getcwd())

from orbital_inference_eurosat import SatellitePreProcessor, TerraMindEuroSAT, NumpyEncoder

def run_stress_tests():
    model_path = "utils/terramind_rf.joblib"
    scaler_path = "utils/terramind_scaler.joblib"
    
    if not os.path.exists(model_path):
        print("Model not found. Run train_ml.py first.")
        return

    model = TerraMindEuroSAT(model_path, scaler_path)
    preprocessor = SatellitePreProcessor()
    
    issues = []
    results = []
    failures = 0

    # --- TEST 1: LOW VARIANCE (Noisy Blank) ---
    low_var_img = np.random.normal(128, 2, (64, 64, 13)) 
    is_passed = preprocessor.validate(low_var_img)
    
    results.append({
        "test_case": "low_variance_noise",
        "expected": "DISCARD",
        "actual": "SEND" if is_passed else "DISCARD",
        "variance_norm": float(np.var(low_var_img / 255.0))
    })
    if is_passed:
        failures += 1
        issues.append({"type": "leakage", "description": "Low-variance noise bypassed filter"})

    # --- TEST 2: SENSOR SATURATION (Whiteout) ---
    bright_img = np.full((64, 64, 13), 250.0) 
    is_passed = preprocessor.validate(bright_img)
    
    results.append({
        "test_case": "sensor_whiteout",
        "expected": "DISCARD",
        "actual": "SEND" if is_passed else "DISCARD",
        "mean_norm": float(np.mean(bright_img / 255.0))
    })
    if is_passed:
        failures += 1
        issues.append({"type": "saturation_leak", "description": "Saturated frame bypassed filter"})

    # --- TEST 3: TEMPORAL DUPLICATE ---
    img1 = np.random.randint(0, 255, (64, 64, 13), dtype=np.uint8)
    img2 = img1.copy()
    img2[0,0,0] = (img2[0,0,0] + 1) % 255
    
    is_duplicate = preprocessor.validate(img2, img1) # True means filtered (is duplicate)
    
    results.append({
        "test_case": "temporal_duplicate",
        "expected": "DISCARD",
        "actual": "DISCARD" if is_duplicate else "SEND",
        "diff_norm": float(np.mean(np.abs(img2/255.0 - img1/255.0)))
    })
    if not is_duplicate:
        failures += 1
        issues.append({"type": "duplicate_leak", "description": "Temporal duplicate bypassed filter"})

    # --- TEST 4: RANDOM NOISE (Confidence Check) ---
    noise_img = np.random.uniform(0, 255, (64, 64, 13))
    # We check if it even passes the preprocessor first
    if preprocessor.validate(noise_img):
        pred, conf = model.classify(noise_img)
        status = "SEND"
    else:
        status = "DISCARD"
        conf = 0.0
        
    results.append({
        "test_case": "random_noise_stability",
        "expected": "DISCARD or LOW_CONF",
        "actual": status,
        "confidence": conf
    })
    if status == "SEND" and conf > 0.6:
        failures += 1
        issues.append({"type": "confidence_flaw", "description": "High-confidence misclassification of noise"})

    # Final Report
    report = {
        "total_tests": len(results),
        "failures_detected": failures,
        "critical_issues": issues,
        "detailed_results": results,
        "summary": "Hardened" if failures == 0 else "Vulnerable"
    }
    
    with open("data/stress_test_report.json", "w") as f:
        json.dump(report, f, indent=2, cls=NumpyEncoder)
    
    print(json.dumps(report, indent=2, cls=NumpyEncoder))

if __name__ == "__main__":
    run_stress_tests()
