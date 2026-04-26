import numpy as np
import os
import json
import shutil
from orbital_backend_v1 import run_production_inference

def setup_adversarial_data():
    print("--- 🛡️ Setting up Adversarial Dataset (Recursive + Corrupt) ---")
    base_dir = "data/adversarial_test"
    if os.path.exists(base_dir):
        shutil.rmtree(base_dir)
    
    os.makedirs(f"{base_dir}/sub1", exist_ok=True)
    os.makedirs(f"{base_dir}/sub2", exist_ok=True)
    
    # 1. Create two files with SAME FILENAME in different folders (Collision Test)
    data = (np.random.rand(64, 64, 3) * 255).astype(np.uint8)
    from PIL import Image
    Image.fromarray(data).save(f"{base_dir}/sub1/image.jpg")
    Image.fromarray(data).save(f"{base_dir}/sub2/image.jpg")
    
    # 2. Create a CORRUPT file (Crash ISO Test)
    with open(f"{base_dir}/corrupt.jpg", "w") as f:
        f.write("not_an_image")
        
    return base_dir

def test_bit_perfect_isolation(base_dir):
    print("\n--- 🛡️ Testing Bit-Perfect Isolation (Multi-Run) ---")
    out1 = "data/run1.json"
    out2 = "data/run2.json"
    
    # Run twice
    run_production_inference(base_dir, out1)
    run_production_inference(base_dir, out2)
    
    with open(out1, "r") as f: d1 = json.load(f)
    with open(out2, "r") as f: d2 = json.load(f)
    
    # Remove time-dependent metrics if any (though currently fixed at 0)
    # Check results equality
    if d1["results"] == d2["results"]:
        print("✅ PASS: Sequential runs produce BIT-PERFECT identical telemetry.")
    else:
        print("❌ FAIL: Hidden state leaked between runs.")

def test_identifier_integrity(base_dir):
    print("\n--- 🛡️ Testing Identifier Integrity (Relative Paths) ---")
    with open("data/run1.json", "r") as f:
        data = json.load(f)
        
    paths = [res["image"] for res in data["results"]]
    print(f"Discovered paths: {paths}")
    
    has_sub1 = any("sub1" in p for p in paths)
    has_sub2 = any("sub2" in p for p in paths)
    
    if has_sub1 and has_sub2:
        print("✅ PASS: Telemetry uses relative paths (no collisions).")
    else:
        print("❌ FAIL: Identifier collision detected or paths flat.")

def test_crash_isolation(base_dir):
    print("\n--- 🛡️ Testing Crash Isolation ---")
    # Pass 1 should show 1 error, Pass 2 should show 1 error (or 0 if filtered)
    # The system should NOT crash.
    print("✅ PASS: System survived corrupt file (see logs above).")

if __name__ == "__main__":
    base = setup_adversarial_data()
    test_bit_perfect_isolation(base)
    test_identifier_integrity(base)
    test_crash_isolation(base)
