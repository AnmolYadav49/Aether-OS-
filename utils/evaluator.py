import sys
import os
# Add project root to sys.path for robust imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import json
from eurosat_loader import EuroSATLoader
from orbital_inference_eurosat import TerraMindEuroSAT

def evaluate_accuracy(base_path, samples_per_class=50):
    loader = EuroSATLoader(base_path)
    model_path = "c:/Users/Anmol Yadav/Desktop/Projects/space-hackathon/utils/terramind_rf.joblib"
    scaler_path = "c:/Users/Anmol Yadav/Desktop/Projects/space-hackathon/utils/terramind_scaler.joblib"
    model = TerraMindEuroSAT(model_path, scaler_path)
    
    classes = loader.get_all_classes()
    total_samples = 0
    correct_predictions = 0
    
    class_accuracy = {}
    
    print(f"\n[EVALUATOR] Evaluating model on {len(classes)} classes ({samples_per_class} samples each)...")
    
    for cls in classes:
        cls_correct = 0
        cls_total = 0
        for i in range(samples_per_class):
            # OFFSET 1000 ensures zero overlap with training data (which used indices 0-200)
            sample_data = loader.get_sample(cls, i + 1000) 
            if sample_data:
                data, _ = sample_data
                pred, _ = model.classify(data)
                if pred == cls:
                    cls_correct += 1
                cls_total += 1
        
        acc = cls_correct / cls_total if cls_total > 0 else 0
        class_accuracy[cls] = acc
        correct_predictions += cls_correct
        total_samples += cls_total
        print(f"[EVALUATOR] {cls}: {acc*100:.1f}%")

    overall_acc = correct_predictions / total_samples if total_samples > 0 else 0
    print(f"\n[EVALUATOR] OVERALL ACCURACY: {overall_acc*100:.2f}%")
    
    return class_accuracy, overall_acc

if __name__ == "__main__":
    base = "c:/Users/Anmol Yadav/Desktop/Projects/space-hackathon/EuroSAT_MS/EuroSAT_MS"
    evaluate_accuracy(base)
