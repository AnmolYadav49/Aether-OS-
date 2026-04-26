import numpy as np
import os
import json
from orbital_backend_v1 import OLCAProcessPipeline, UniversalLoader
from utils.stability_guard import OrbitalStabilityGuard

def test_multispectral_robustness():
    print("--- 🛡️ Testing Multispectral Robustness (4-Band Guard) ---")
    pipeline = OLCAProcessPipeline("utils/terramind_rf.joblib", "utils/terramind_scaler.joblib")
    
    # 4-band image (RGB + NIR)
    # BEFORE: Crashed at line 82
    # AFTER: Should pass with zero-proxy for indices > 3
    bad_data = np.zeros((64, 64, 4))
    try:
        res = pipeline.extract_and_classify(bad_data)
        print("✅ PASS: 4-band image processed without IndexError.")
    except IndexError:
        print("❌ FAIL: System still crashes on 4-band data.")

def test_confidence_clamping():
    print("\n--- 🛡️ Testing Global Confidence Clamping (Overflow Guard) ---")
    guard = OrbitalStabilityGuard()
    
    # High raw prob + fairness boost to force overflow
    probs = np.zeros(10)
    probs[0] = 0.999
    
    # Trigger scenario where boosts could exceed 1.0
    res = guard.calibrate_and_gate(probs, "Forest", 0.999, adaptive_threshold=0.4, fairness_boost_classes=["Forest"])
    
    conf = res['confidence']
    print(f"Resulting Confidence: {conf}")
    if conf <= 1.0:
        print("✅ PASS: Confidence is clamped at or below 1.0.")
    else:
        print(f"❌ FAIL: Confidence overflowed to {conf}.")

def test_safety_alignment():
    print("\n--- 🛡️ Testing Safety Logic Alignment (Temperature Check) ---")
    guard = OrbitalStabilityGuard()
    
    # Compare clean vs noisy batch behavior
    probs = np.array([0.6, 0.1, 0.1, 0.1, 0.1])
    
    # Clean batch (T=2.5)
    res_clean = guard.calibrate_and_gate(probs, "Forest", 0.6, adaptive_threshold=0.6)
    # Noisy batch (T=3.0)
    res_noisy = guard.calibrate_and_gate(probs, "Forest", 0.6, adaptive_threshold=0.4)
    
    print(f"Clean Batch T={guard.T} Conf: {res_clean['confidence']}")
    # Noisy should be LOWER because T is HIGHER (more smoothing)
    if res_noisy['confidence'] <= res_clean['confidence']:
         print("✅ PASS: System correctly increases caution (lowers conf) on noisy batches.")
    else:
         print("❌ FAIL: System still has inverse safety logic (conf rose on noise).")

def test_memory_efficient_pipeline():
    print("\n--- 🛡️ Testing Memory-Efficient Streaming Pipeline ---")
    # Simulate a folder with dummy files
    if not os.path.exists("data/temp_test"): os.makedirs("data/temp_test")
    
    # We test if the refactored 'run_production_inference' still works
    from orbital_backend_v1 import run_production_inference
    
    # Create one valid image to avoid empty folder issues
    from PIL import Image
    im = Image.fromarray(np.zeros((64, 64, 3), dtype=np.uint8))
    im.save("data/temp_test/test.jpg")
    
    try:
        run_production_inference("data/temp_test", "data/temp_test/output.json")
        with open("data/temp_test/output.json", "r") as f:
            out = json.load(f)
            if out["total_images"] == 1:
                print("✅ PASS: Refactored streaming pipeline is functional.")
    except Exception as e:
        print(f"❌ FAIL: Streaming pipeline error: {e}")

if __name__ == "__main__":
    test_multispectral_robustness()
    test_confidence_clamping()
    test_safety_alignment()
    test_memory_efficient_pipeline()
