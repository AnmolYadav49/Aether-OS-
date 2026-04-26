import os
import sys
# Add project root to sys.path for robust imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import json
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from eurosat_loader import EuroSATLoader

class TerraMindMLTrainer:
    def __init__(self, base_path):
        self.loader = EuroSATLoader(base_path)
        self.model_path = "c:/Users/Anmol Yadav/Desktop/Projects/space-hackathon/utils/terramind_rf.joblib"
        self.scaler_path = "c:/Users/Anmol Yadav/Desktop/Projects/space-hackathon/utils/terramind_scaler.joblib"

    def extract_features(self, data):
        # 29-D signature: 13 means + 13 stds + 3 indices
        avg_sig = np.mean(data, axis=(0, 1))
        std_sig = np.std(data, axis=(0, 1))
        
        # Indices
        ndvi = (data[:,:,7] - data[:,:,3]) / (data[:,:,7] + data[:,:,3] + 1e-6)
        ndwi = (data[:,:,2] - data[:,:,7]) / (data[:,:,2] + data[:,:,7] + 1e-6)
        ndbi = (data[:,:,10] - data[:,:,7]) / (data[:,:,10] + data[:,:,7] + 1e-6)
        
        indices = np.array([np.mean(ndvi), np.mean(ndwi), np.mean(ndbi)])
        return np.concatenate([avg_sig, std_sig, indices])

    def train(self, samples_per_class=500):
        classes = self.loader.get_all_classes()
        X = []
        y = []
        
        print(f"[TRAINER-ML] Collecting data for {len(classes)} classes...")
        for cls in classes:
            for i in range(samples_per_class):
                sample_data = self.loader.get_sample(cls, i)
                if sample_data:
                    data, _ = sample_data
                    features = self.extract_features(data)
                    X.append(features)
                    y.append(cls)
        
        X = np.array(X)
        y = np.array(y)
        
        # Feature Scaling
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Split into training and validation sets
        X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
        
        print(f"[TRAINER-ML] Training Calibrated Random Forest on {len(X_train)} samples...")
        # Balanced Regularization
        rf = RandomForestClassifier(
            n_estimators=100, 
            max_depth=12,           # Increased depth for precision
            min_samples_leaf=2,      # Smaller leaf allowed
            max_features='sqrt',
            random_state=42
        )
        rf.fit(X_train, y_train)
        
        # Save both
        joblib.dump(rf, self.model_path)
        joblib.dump(scaler, self.scaler_path)
        print(f"[TRAINER-ML] Model and Scaler saved.")
        
        # Internal Validation
        train_score = rf.score(X_train, y_train)
        test_score = rf.score(X_test, y_test)
        print(f"[TRAINER-ML] Training Accuracy: {train_score*100:.2f}%")
        print(f"[TRAINER-ML] Test (Generalization) Accuracy: {test_score*100:.2f}%")
        return rf

if __name__ == "__main__":
    base = "c:/Users/Anmol Yadav/Desktop/Projects/space-hackathon/EuroSAT_MS/EuroSAT_MS"
    trainer = TerraMindMLTrainer(base)
    trainer.train(500) # Full calibration run

if __name__ == "__main__":
    base = "c:/Users/Anmol Yadav/Desktop/Projects/space-hackathon/EuroSAT_MS/EuroSAT_MS"
    trainer = TerraMindMLTrainer(base)
    trainer.train(200) # Use 200 samples per class for robust training
