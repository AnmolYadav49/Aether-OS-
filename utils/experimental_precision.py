import numpy as np
import json
import os
from collections import deque

class ExperimentalPrecisionModule:
    """
    Experimental Precision Layer (v2.1 - Hardened)
    Improvements: Non-destructive Validator-only Prototypes, Soft Temporal Guards.
    """
    def __init__(self, profiles_path="utils/spectral_profiles.json"):
        # 1. Balanced Prototype Buffers (Memory for centers)
        if os.path.exists(profiles_path):
            with open(profiles_path, "r") as f:
                self.centers = {k: np.array(v) for k, v in json.load(f).items()}
        else:
            self.centers = {}
        
        # Per-class queues for centroid stability (max 50 each)
        self.buffers = {cls: deque(maxlen=50) for cls in self.centers.keys()}
        
        # 2. Temporal State & Momentum
        self.prev_emb = None
        self.prev_label = None
        self.history = deque(maxlen=3)

    def _cosine_sim(self, e1, e2):
        e1, e2 = e1.flatten(), e2.flatten()
        return np.dot(e1, e2) / (np.linalg.norm(e1) * np.linalg.norm(e2) + 1e-8)

    def refine_prediction(self, embedding, label, conf, base_probs=None, patch_results=None):
        """
        Hardened Refinement (v2.1): Uses prototypes as confidence validators and 
        temporal logic as stabilizers, never as blockers.
        """
        status = "high_confidence"
        status_flags = []
        refined_conf = conf
        
        # --- A. CLASS PROTOTYPE VALIDATION ---
        if label in self.centers:
            center = self.centers[label]
            sim = self._cosine_sim(embedding, center)
            if sim < 0.80:
                status = "low_confidence"
                status_flags.append("prototype_low_match")
            
            # Balanced Update: Only update if high confidence
            if conf >= 0.6:
                if label not in self.buffers: self.buffers[label] = deque(maxlen=50)
                self.buffers[label].append(embedding.flatten())
                self.centers[label] = np.mean(self.buffers[label], axis=0)

        # --- B. CLASSIFIER MARGIN CHECK ---
        if base_probs is not None:
            sorted_probs = np.sort(base_probs)[::-1]
            if len(sorted_probs) >= 2:
                margin = sorted_probs[0] - sorted_probs[1]
                if margin < 0.10:
                    status = "uncertain"
                    status_flags.append("low_margin")

        # --- C. PATCH ANALYSIS SAFETY ---
        if patch_results:
            labels = [r[0] for r in patch_results]
            unique_labels, counts = np.unique(labels, return_counts=True)
            disagreement_ratio = 1.0 - (np.max(counts) / len(patch_results))
            
            if disagreement_ratio > 0.4:
                status = "uncertain"
                status_flags.append("spatial_discord")

        # --- D. TEMPORAL STABILIZATION (SOFT) ---
        if self.prev_emb is not None:
            sim = self._cosine_sim(embedding, self.prev_emb)
            delta = 1.0 - sim
            
            # Rapid Change Bypass
            if delta > 0.25:
                # Scene has changed significantly, skip temporal penalty
                status_flags.append("rapid_change_accepted")
            elif label != self.prev_label:
                # Change Momentum check
                history_count = self.history.count(label)
                if conf < 0.7 and history_count < 1:
                    # Require consistency for low-conf changes
                    status = "low_confidence"
                    refined_conf *= 0.85
                    status_flags.append("temporal_stabilization_penalty")
                elif sim > 0.9:
                    # visual similarity is high but label changed -> risky
                    refined_conf *= 0.85
                    status = "low_confidence"
                    status_flags.append("visual_persistence_warning")

        # Update History
        self.history.append(label)
        self.prev_emb = embedding
        self.prev_label = label

        return {
            "label": label, # Always preserve the original label (FIX 1A)
            "confidence": round(float(refined_conf), 4),
            "status": status,
            "flags": status_flags
        }
