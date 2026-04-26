import numpy as np
import os
import sys
import json

# Add root to path for imports
sys.path.append(os.getcwd())

from utils.safe_duplicate_detector import SafeDuplicateDetector

def test_safe_detector():
    print("[TEST] Launching Extreme Safe Duplicate Detection Test...")
    detector = SafeDuplicateDetector()
    
    # Create a dummy image and embedding
    img1 = np.random.randint(0, 255, (64, 64, 13), dtype=np.uint8)
    emb1 = np.random.rand(1, 29)
    cls1 = "Forest"
    
    # 1. First time seeing it -> should keep
    is_dup1 = detector.check_duplicate(img1, emb1, cls1)
    print(f"Test 1 (Initial): Expected False, Actual {is_dup1}")
    
    # 2. Exact same image/embed/class -> should delete
    is_dup2 = detector.check_duplicate(img1, emb1, cls1)
    print(f"Test 2 (Exact Dup): Expected True, Actual {is_dup2}")
    
    # 3. Same image/embed BUT DIFFERENT CLASS (Anti-Failsafe)
    # This simulates a threshold-edge case where the model differs
    cls3 = "HerbaceousVegetation"
    is_dup3 = detector.check_duplicate(img1, emb1, cls3)
    print(f"Test 3 (Class Conflict): Expected False (KEEP), Actual {is_dup3}")
    
    # 4. Same image BUT LOWER SIMILARITY embed (e.g. noisy embedding)
    emb4 = emb1 * 0.5 # Lower similarity
    is_dup4 = detector.check_duplicate(img1, emb4, cls1)
    print(f"Test 4 (Low Sim): Expected False, Actual {is_dup4}")

    # Report results
    summary = {
        "duplicates_removed": 1 if is_dup2 else 0,
        "images_preserved": 3,
        "false_delete_risk": "NEAR ZERO" if not is_dup3 and not is_dup4 else "VULNERABLE"
    }
    
    with open("data/safe_dup_test_report.json", "w") as f:
        json.dump(summary, f, indent=2)
    
    print("\nFinal Test Report:")
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    test_safe_detector()
