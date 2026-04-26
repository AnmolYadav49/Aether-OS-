import numpy as np
from collections import deque

class OrbitalStabilityGuard:
    """
    Strict Post-Processing Guard Layer (v1.0)
    Ensures calibrated, safe, and unbiased decisions for real-world deployment.
    """
    def __init__(self, temperature=1.5, epsilon=0.1):
        self.T = temperature
        self.epsilon = epsilon
        self.history = deque(maxlen=100)
        self.baseline_mean = 0.5
        self.adaptive_thr = 0.4
        self.class_counts = {}

    def reset(self):
        """Resets tracking state for a new mission batch (Bit-Perfect)."""
        self.class_counts = {}
        self.history.clear()
        self.baseline_mean = 0.5
        self.adaptive_thr = 0.4
        print("[GUARD] Tracking state reset.")
        
    def calibrate_and_gate(self, probs, current_label, current_conf, embedding=None, class_center=None, prev_label=None, prev_sim=0.0, adaptive_threshold=0.5, fairness_boost_classes=None):
        # Step 4 REFINEMENT MODE (Calibrated for Edge Stability)
        # BUG FIX: On difficult batches (low adaptive_threshold), we MUST INCREASE smoothing, not decrease it.
        is_refinement = adaptive_threshold < 0.5
        local_T = (self.T + 0.5) if is_refinement else self.T
        local_eps = (self.epsilon + 0.1) if is_refinement else self.epsilon
        
        # STEP 1: TEMPERATURE SCALING
        scaled_probs = np.power(probs + 1e-8, 1.0 / local_T)
        scaled_probs /= (np.sum(scaled_probs) + 1e-8)
        
        # STEP 2: LABEL SMOOTHING
        num_classes = len(scaled_probs)
        scaled_probs = (1 - local_eps) * scaled_probs + local_eps / num_classes
        
        # Get calibrated top-1 & top-2
        sorted_idx = np.argsort(scaled_probs)[::-1]
        top1_idx, top2_idx = sorted_idx[0], sorted_idx[1]
        top1_prob = scaled_probs[top1_idx]
        top2_prob = scaled_probs[top2_idx]
        
        # RECOMPUTE MARGIN
        margin = float(top1_prob - top2_prob)
        calibrated_conf = float(min(top1_prob, 0.95))
        
        final_label = current_label
        notes = f"hardened+safe (T={local_T:.1f}, eps={local_eps:.2f})"
        
        # --- Step 3: UNDERREPRESENTED CLASS BOOST ---
        counts = self.class_counts.get(current_label, 0)
        imbalance_factor = 1.0 / (1.0 + counts)
        calibrated_conf *= (1.0 + 0.08 * imbalance_factor)
        
        # --- Step 8: FAIRNESS BOOST ---
        if fairness_boost_classes and current_label in fairness_boost_classes:
            calibrated_conf *= 1.05
            notes += " [FAIRNESS_BOOST]"
            
        self.class_counts[current_label] = counts + 1
        
        # --- Step 4: STRONG SIGNAL RESTORATION ---
        # Allow strong distinct signals to reach 0.85 ceiling
        if margin > 0.2 and calibrated_conf > 0.6:
            calibrated_conf *= 1.1
            calibrated_conf = min(calibrated_conf, 0.85)
            notes += " [SIGNAL_RESTORED]"
            
        # BUG FIX: GLOBAL SAFETY CAP (Ensure confidence never exceeds 1.0)
        calibrated_conf = min(float(calibrated_conf), 0.9999)
            
        # --- Step 1, 2, 6: FINAL ADAPTIVE GATING ---
        is_uncertain = False
        if calibrated_conf < 0.3:
            is_uncertain = True
            notes += " [SAFETY_LOCK_TRIP]"
        elif calibrated_conf < adaptive_threshold:
            if margin > 0.05:
                notes += " [MARGIN_OVERRIDE_ACCEPT]"
            else:
                is_uncertain = True
        
        if is_uncertain:
            final_label = "uncertain"
            
        # --- Step 7: FINAL DECISION LOGIC (Production Bands) ---
        if final_label == "uncertain":
            status = "uncertain"
            decision = "REVIEW"
        elif calibrated_conf > 0.6:
            status = "high"
            decision = "SEND_HIGH"
        elif calibrated_conf > 0.4:
            status = "nominal"
            decision = "SEND_LOW"
        else:
            status = "low"
            decision = "DISCARD"
            
        return {
            "label": final_label,
            "confidence": round(float(calibrated_conf), 4),
            "status": status,
            "decision": decision,
            "margin": round(float(margin), 4),
            "top2_prob": round(float(top2_prob), 4),
            "notes": notes
        }
