import numpy as np
import os
import json
from orbital_backend_v1 import OLCAProcessPipeline, run_production_inference

def test_recursive_discovery():
    print("--- 🛡️ Testing Recursive Discovery ---")
    # Create nested structure
    os.makedirs("data/recursive_test/sub1/sub2", exist_ok=True)
    from PIL import Image
    im = Image.fromarray(np.zeros((64, 64, 3), dtype=np.uint8))
    im.save("data/recursive_test/sub1/test1.jpg")
    im.save("data/recursive_test/sub1/sub2/test2.jpg")
    
    from utils.eurosat_loader import UniversalLoader
    loader = UniversalLoader("data/recursive_test")
    print(f"Found files: {len(loader.files)}")
    if len(loader.files) == 2:
        print("✅ PASS: Recursive discovery found all nested images.")
    else:
        print(f"❌ FAIL: Recursive discovery found {len(loader.files)} images, expected 2.")

def test_state_isolation():
    print("\n--- 🛡️ Testing State Isolation (Mission Persistence Check) ---")
    
    # We will process two identical batches and ensure results are identical 
    # even when processed consecutively with the SAME pipeline object.
    
    # 1. Setup Data: 10 identical images
    os.makedirs("data/isolation_batch", exist_ok=True)
    from PIL import Image
    im = Image.fromarray(np.zeros((64, 64, 3), dtype=np.uint8))
    for i in range(10):
        im.save(f"data/isolation_batch/img_{i}.jpg")
    
    pipeline = OLCAProcessPipeline("utils/terramind_rf.joblib", "utils/terramind_scaler.joblib")
    
    # FIRST RUN
    print("Executing Mission 1...")
    run_production_inference("data/isolation_batch", "data/mission1.json")
    with open("data/mission1.json", "r") as f:
        res1 = json.load(f)
    
    # SECOND RUN (Immediate Succession)
    print("Executing Mission 2...")
    run_production_inference("data/isolation_batch", "data/mission2.json")
    with open("data/mission2.json", "r") as f:
        res2 = json.load(f)
        
    # Check if Mission 2 results match Mission 1 (Deterministic Isolation)
    # If rarity scores or class counts leaked, priorities would change.
    p1 = [r["priority"] for r in res1["results"]]
    p2 = [r["priority"] for r in res2["results"]]
    
    if p1 == p2:
        print("✅ PASS: State isolation confirmed. Mission 2 results are identical to Mission 1.")
    else:
        print("❌ FAIL: State leakage detected! Mission 2 results deviated from Mission 1.")
        print(f"M1: {p1[:3]}...")
        print(f"M2: {p2[:3]}...")

if __name__ == "__main__":
    test_recursive_discovery()
    test_state_isolation()
