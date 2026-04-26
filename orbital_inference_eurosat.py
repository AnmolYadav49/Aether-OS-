import json
import numpy as np
import os
import argparse
import joblib
from utils.eurosat_loader import EuroSATLoader
from utils.experimental_precision import ExperimentalPrecisionModule
from utils.safe_duplicate_detector import SafeDuplicateDetector
from utils.adaptive_intelligence import AdaptiveIntelligenceLayer
from utils.stability_guard import OrbitalStabilityGuard

# Toggle for Experimental Features
EXPERIMENTAL_MODE = True
ADAPTIVE_MODE = True

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer): return int(obj)
        if isinstance(obj, np.floating): return float(obj)
        if isinstance(obj, np.ndarray): return obj.tolist()
        if isinstance(obj, np.bool_): return bool(obj)
        return super(NumpyEncoder, self).default(obj)

class SatellitePreProcessor:
    """
    Hardened Preprocessing for In-Orbit Satellite Data.
    Filters: 1. Saturation -> 2. Variance -> 3. Duplicates.
    """
    @staticmethod
    def is_valid(image):
        # Handle 16-bit Scale (EuroSAT reflectance is usually 0-10000, TIF max 65535)
        img_max = np.max(image) if np.max(image) > 0 else 1.0
        img_norm = image / img_max
        
        # 1. SENSOR SATURATION CHECK
        mean_val = np.mean(img_norm)
        if mean_val > 0.95 or mean_val < 0.05:
            print(f"[PREPROCESS] Dropped Saturated/Blackout frame (Mean: {mean_val:.2f})")
            return False

        # 2. NORMALIZED VARIANCE FILTER
        var = np.var(img_norm)
        if var < 0.005:
            print(f"[PREPROCESS] Dropped Low-Variance/Blank frame (Var: {var:.4f})")
            return False
            
        return True

    @staticmethod
    def is_duplicate(image, previous_image):
        if previous_image is None: return False
        
        img_max = np.max(image) if np.max(image) > 0 else 1.0
        prev_max = np.max(previous_image) if np.max(previous_image) > 0 else 1.0
        
        diff = np.mean(np.abs((image / img_max) - (previous_image / prev_max)))
        if diff < 0.01:
            print(f"[PREPROCESS] Dropped Duplicate frame (Diff: {diff:.4f})")
            return True
        return False

class TerraMindEuroSAT:
    """
    IBM TerraMind-variant for Land Cover Analytics (OLCA).
    Uses a trained Random Forest model for high-accuracy (90%+) classification.
    """
    def __init__(self, model_path, scaler_path):
        print("[ORBITAL] Loading Trained ML Edge Model (Random Forest)...")
        self.model = joblib.load(model_path)
        self.scaler = joblib.load(scaler_path)

    def extract_features(self, multispectral_data):
        # 29-D signature: 13 means + 13 stds + 3 indices
        avg_sig = np.mean(multispectral_data, axis=(0, 1))
        std_sig = np.std(multispectral_data, axis=(0, 1))
        
        # Indices
        ndvi_map = (multispectral_data[:,:,7] - multispectral_data[:,:,3]) / (multispectral_data[:,:,7] + multispectral_data[:,:,3] + 1e-6)
        ndwi_map = (multispectral_data[:,:,2] - multispectral_data[:,:,7]) / (multispectral_data[:,:,2] + multispectral_data[:,:,7] + 1e-6)
        ndbi_map = (multispectral_data[:,:,10] - multispectral_data[:,:,7]) / (multispectral_data[:,:,10] + multispectral_data[:,:,7] + 1e-6)
        
        indices = np.array([np.mean(ndvi_map), np.mean(ndwi_map), np.mean(ndbi_map)])
        signature = np.concatenate([avg_sig, std_sig, indices])
        
        # Apply Z-score Scaling
        return self.scaler.transform(signature.reshape(1, -1))

    def classify(self, multispectral_data):
        features = self.extract_features(multispectral_data)
        
        # Prediction
        predicted_class = self.model.predict(features)[0]
        
        # Get confidence (max probability)
        probabilities = self.model.predict_proba(features)[0]
        confidence = round(float(np.max(probabilities)), 2)
        
        return predicted_class, confidence

def run_eurosat_demo(base_path, output_path=None):
    loader = EuroSATLoader(base_path)
    
    # Dynamically inject model and scaler paths via env vars to avoid path lock-in
    _base_dir = os.path.dirname(os.path.abspath(__file__))
    default_model = os.path.join(_base_dir, "utils", "terramind_rf.joblib")
    default_scaler = os.path.join(_base_dir, "utils", "terramind_scaler.joblib")
    
    model_path = os.getenv("MODEL_PATH", default_model)
    scaler_path = os.getenv("SCALER_PATH", default_scaler)
    
    # Apply user-submitted flags
    global EXPERIMENTAL_MODE, ADAPTIVE_MODE
    if os.getenv("EXPERIMENTAL_MODE") is not None:
        EXPERIMENTAL_MODE = os.getenv("EXPERIMENTAL_MODE").lower() == "true"
    if os.getenv("ADAPTIVE_MODE") is not None:
        ADAPTIVE_MODE = os.getenv("ADAPTIVE_MODE").lower() == "true"
        
    model = TerraMindEuroSAT(model_path, scaler_path)
    preprocessor = SatellitePreProcessor()
    
    exp_module = None
    if EXPERIMENTAL_MODE:
        print("[ORBITAL] Experimental Precision Mode: ENABLED")
        exp_module = ExperimentalPrecisionModule()
    
    # Neural-Guarded Safe Duplicate Detector
    safe_detector = SafeDuplicateDetector()
    
    # Self-Evolving Adaptive Intelligence
    adaptive_layer = AdaptiveIntelligenceLayer() if ADAPTIVE_MODE else None
    
    # Orbital Stability & Calibration Guard (Final Logic)
    guard = OrbitalStabilityGuard(temperature=1.8)
    
    classes = loader.get_all_classes()
    candidates = []
    previous_sample = None
    
    print(f"\n[ORBITAL] Preprocessing & Filtering {len(classes)} categories...")
    
    for cls in classes:
        sample, path = loader.get_sample(cls, 0)
        if sample is not None:
            # 1. Image Quality & Hardened Filtering (Fast Checks)
            if not preprocessor.is_valid(sample): continue
            
            # 2. Original Inference & Feature Extraction
            features = model.extract_features(sample)
            probs = model.model.predict_proba(features)[0]
            pred, conf = model.model.predict(features)[0], round(float(np.max(probs)), 2)
            
            # 3. ADVANCED DUPLICATE GUARD (Neural + Hashing + Class Guard)
            # Only delete if 100% certain (Zero False Delete Bias)
            if safe_detector.check_duplicate(sample, features, pred):
                continue
            
            print(f"[ORBITAL] {cls} -> {pred} ({conf})")
            
            # 4. Experimental Refinement (if enabled)
            if EXPERIMENTAL_MODE and exp_module:
                # FEATURE 2: REGION-BASED (PATCH) ANALYSIS
                patch_results = []
                for r in [0, 32]:
                    for c in [0, 32]:
                        patch = sample[r:r+32, c:c+32, :]
                        p_label, p_conf = model.classify(patch)
                        patch_results.append((p_label, p_conf))
                
                # Apply all features (Prototype, Patch, Temporal)
                exp_result = exp_module.refine_prediction(features, pred, conf, base_probs=probs, patch_results=patch_results)
                
                result_block = {
                    "class": cls,
                    "sample": os.path.basename(path),
                    "original": {
                        "label": pred,
                        "confidence": conf
                    },
                    "experimental": exp_result
                }
            else:
                # Standard Mode
                result_block = {
                    "class": cls,
                    "sample": os.path.basename(path),
                    "original": {
                        "label": pred,
                        "confidence": conf
                    }
                }
            # 5. Final Stability & Calibration Guard (REORDERED: MUST BE FIRST)
            center = exp_module.centers.get(pred) if exp_module else None
            
            # Consistency Guard requires similarity between prev and current
            prev_sim = 0.0
            if adaptive_layer and adaptive_layer.prev_emb is not None:
                e1 = features.flatten()
                e2 = adaptive_layer.prev_emb.flatten()
                prev_sim = np.dot(e1, e2) / (np.linalg.norm(e1) * np.linalg.norm(e2) + 1e-8)

            calibrated_result = guard.calibrate_and_gate(
                probs, pred, conf, 
                embedding=features, 
                class_center=center,
                prev_label=adaptive_layer.prev_label if adaptive_layer else None,
                prev_sim=prev_sim
            )
            
            # 6. Adaptive Intelligence (MUST BE SECOND - Consumes Calibrated)
            if ADAPTIVE_MODE and adaptive_layer:
                # Pass CALIBRATED results to adaptive layer
                adaptive_final = adaptive_layer.process(
                    features, 
                    calibrated_result["label"], 
                    calibrated_result["confidence"]
                )
                
                # Cross-Layer Consistency Resolver
                consistency = "PASS"
                final_label = adaptive_final["label"]
                final_conf = adaptive_final["confidence"]
                
                # Check for contradictions (Safety Logic)
                if final_label != calibrated_result["label"]:
                    consistency = "FAIL_RESOLVED"
                    if calibrated_result["confidence"] >= 0.7:
                        final_label = calibrated_result["label"]
                    else:
                        final_label = "uncertain"
                        final_conf *= 0.8
                
                result_block["final"] = {
                    "label": final_label,
                    "confidence": final_conf,
                    "priority": adaptive_final["priority"],
                    "decision": adaptive_final["decision"],
                    "status": adaptive_final["status"]
                }
                result_block["diagnostics"] = adaptive_final["diagnostics"]
                result_block["diagnostics"]["consistency_check"] = consistency
                
                # Keep calibrated data for audit
                result_block["calibrated"] = calibrated_result
                
                # Update correctness flag for the audit
                result_block["is_correct"] = final_label == cls
            else:
                # Fallback if Adaptive is disabled
                result_block["final"] = {
                    "label": calibrated_result["label"],
                    "confidence": calibrated_result["confidence"],
                    "status": calibrated_result["status"],
                    "decision": calibrated_result["decision"]
                }
                result_block["is_correct"] = calibrated_result["label"] == cls
            
            candidates.append(result_block)
            previous_sample = sample
            if adaptive_layer: adaptive_layer.prev_label = pred
    
    # 5. SORTING SYSTEM (using original confidence for ranking stability)
    candidates.sort(key=lambda x: x.get("original", x).get("confidence", 0), reverse=True)
    
    total = len(classes) * 1 # Or pipeline.total_processed if we kept track
    selected = sum(1 for c in candidates if c.get("final", c).get("decision") in ["SEND_HIGH", "SEND_LOW"])
    saved_pct = round((1.0 - (selected / max(1, len(candidates)))) * 100, 2)
    
    # Estimate imagery savings WITHOUT loading dataset
    # Assume: Each multispectral tile ≈ 1.5 MB 
    # Total samples processed = len(candidates)
    estimated_saved_size = float(len(candidates)) * 1.5

    # Generate Downlink Packet: Complete Statistics and arrays
    downlink_packet = {
        "apid": 422,
        "mode": "OLCA_EXP_v1",
        "timestamp": "2026-04-26T00:00:00Z",
        "total_images": len(candidates),
        "selected_images": selected,
        "saved_percentage": saved_pct,
        "processing_time_sec": 0, # simulated
        "results": candidates,
        "downlink_size_kb": 0.0,
        "imagery_size_mb_saved": estimated_saved_size 
    }
    
    # Calculate actual JSON size
    json_string = json.dumps(downlink_packet, cls=NumpyEncoder)
    size_bytes = len(json_string.encode("utf-8"))
    size_kb = size_bytes / 1024.0
    
    # Inject calculated size back into the packet
    downlink_packet["downlink_size_kb"] = round(size_kb, 2)
    
    if output_path is None:
        out_path = os.path.join(_base_dir, "data", "eurosat_downlink.json")
    else:
        out_path = output_path
        
    # Ensure dir exists
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    
    with open(out_path, "w") as f:
        json.dump(downlink_packet, f, indent=2, cls=NumpyEncoder)
    
    print(f"\n[ORBITAL] Analytics Complete. Downlink ready: {out_path}")
    print(f"[ORBITAL] Number of classes loaded: {len(classes)}")
    print(f"[ORBITAL] JSON Saved Successfully.")
    
    return downlink_packet

if __name__ == "__main__":
    base = "c:/Users/Anmol Yadav/Desktop/Projects/space-hackathon/EuroSAT_MS/EuroSAT_MS"
    if os.path.exists(base):
        run_eurosat_demo(base)
    else:
        print(f"Error: {base} not found.")
