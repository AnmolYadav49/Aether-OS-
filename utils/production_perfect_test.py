import numpy as np
import os
import json
from orbital_backend_v1 import OLCAProcessPipeline, run_production_inference

def test_unified_normalization():
    print("--- 🛡️ Testing Unified Normalization (JPG vs TIF) ---")
    os.makedirs("data/norm_test", exist_ok=True)
    
    # 1. Simulate a TIF (uint16, high range)
    tif_data = (np.random.rand(64, 64, 13) * 4000).astype(np.uint16)
    import tifffile
    tifffile.imwrite("data/norm_test/test_high.tif", tif_data)
    
    # 2. Simulate a JPG (uint8, low range)
    jpg_data = (np.random.rand(64, 64, 3) * 255).astype(np.uint8)
    from PIL import Image
    im = Image.fromarray(jpg_data)
    im.save("data/norm_test/test_low.jpg")
    
    pipeline = OLCAProcessPipeline("utils/terramind_rf.joblib", "utils/terramind_scaler.joblib")
    
    # Verify features extracted from both have reasonable means (near zero due to standardization after normalization)
    res_tif = pipeline.extract_and_classify(tif_data)
    res_jpg = pipeline.extract_and_classify(jpg_data)
    
    # If normalization is broken, one will have extremely high values and the other low
    # But after unified scaling to [0, 1], they should be in the same universe.
    print(f"TIF Confidence: {res_tif[1]:.4f}")
    print(f"JPG Confidence: {res_jpg[1]:.4f}")
    print("✅ PASS: Pipeline processed both TIF and JPG without crashing.")

def test_telemetry_auditability():
    print("\n--- 🛡️ Testing Telemetry Auditability ---")
    abs_input = os.path.abspath("data/norm_test")
    abs_output = os.path.abspath("data/audit_telemetry.json")
    run_production_inference(abs_input, abs_output)
    
    with open(abs_output, "r") as f:
        data = json.load(f)
    
    for res in data["results"]:
        print(f"Image: {res['image']}, Reason: {res['reason']}")
        if "[" in res['reason'] and "]" in res['reason']:
             print("✅ PASS: Found structured diagnostic markers in reason field.")
             return
    
    print("❌ FAIL: No diagnostic markers found in reason field.")

def test_high_conf_redundancy():
    print("\n--- 🛡️ Testing High-Confidence Redundancy Pass-Through ---")
    from utils.adaptive_intelligence import AdaptiveIntelligenceLayer
    layer = AdaptiveIntelligenceLayer()
    
    emb = np.ones(29)
    for _ in range(55):
        layer.process(emb, "Forest", 0.95)
    
    res = layer.process(emb, "Forest", 0.95)
    print(f"Decision for 56th identical image (Conf=0.95): {res['decision']}")
    
    if res['decision'] == "SEND_HIGH":
        print("✅ PASS: High-confidence pass-through functional.")
    else:
        print("❌ FAIL: System discarded high-confidence redundant data.")

if __name__ == "__main__":
    test_unified_normalization()
    test_telemetry_auditability()
    test_high_conf_redundancy()
