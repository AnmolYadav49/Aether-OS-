import os
import sys
# Add project root to sys.path for robust imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from eurosat_loader import EuroSATLoader
import json
import joblib

class SpectralProfileTrainer:
    def __init__(self, base_path, scaler_path="utils/terramind_scaler.joblib"):
        self.loader = EuroSATLoader(base_path)
        self.scaler = joblib.load(scaler_path)
        self.profiles = {}

    def train(self, samples_per_class=50):
        classes = self.loader.get_all_classes()
        print(f"[TRAINER] Starting spectral profiling on {len(classes)} classes...")
        
        for cls in classes:
            print(f"[TRAINER] Profiling {cls}...")
            class_samples = []
            for i in range(samples_per_class):
                sample_data = self.loader.get_sample(cls, i)
                if sample_data:
                    data, _ = sample_data
                    # data shape is (64, 64, 13)
                    # Extract Mean and Variance for each band
                    avg_signature = np.mean(data, axis=(0, 1))
                    std_signature = np.std(data, axis=(0, 1))
                    
                    # Spectral Indices (Sentinel-2 band indices: B03=2, B04=3, B08=7, B11=10)
                    # NDVI: (NIR - Red) / (NIR + Red)
                    ndvi = (data[:,:,7] - data[:,:,3]) / (data[:,:,7] + data[:,:,3] + 1e-6)
                    # NDWI: (Green - NIR) / (Green + NIR)
                    ndwi = (data[:,:,2] - data[:,:,7]) / (data[:,:,2] + data[:,:,7] + 1e-6)
                    # NDBI: (SWIR - NIR) / (SWIR + NIR)
                    ndbi = (data[:,:,10] - data[:,:,7]) / (data[:,:,10] + data[:,:,7] + 1e-6)
                    
                    indices = np.array([np.mean(ndvi), np.mean(ndwi), np.mean(ndbi)])
                    
                    combined = np.concatenate([avg_signature, std_signature, indices])
                    # Apply Z-score scaling to match inference embedding space
                    scaled = self.scaler.transform(combined.reshape(1, -1))[0]
                    class_samples.append(scaled)
            
            if class_samples:
                self.profiles[cls] = np.mean(class_samples, axis=0).tolist()
        
        output_path = "c:/Users/Anmol Yadav/Desktop/Projects/space-hackathon/utils/spectral_profiles.json"
        with open(output_path, "w") as f:
            json.dump(self.profiles, f, indent=2)
        
        print(f"[TRAINER] Training complete. Profiles saved to {output_path}")
        return self.profiles

if __name__ == "__main__":
    base = "c:/Users/Anmol Yadav/Desktop/Projects/space-hackathon/EuroSAT_MS/EuroSAT_MS"
    trainer = SpectralProfileTrainer(base)
    trainer.train(samples_per_class=100) # Sample 100 images per class for high accuracy
