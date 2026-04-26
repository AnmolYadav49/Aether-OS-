import numpy as np
from collections import deque

class AdaptiveIntelligenceLayer:
    """
    Adaptive Intelligence Layer (v2.0 - Hardened)
    Consumes calibrated signals only and implements dual-condition rarity detection.
    """
    def __init__(self, memory_size=50):
        self.memory_size = memory_size
        self.class_counts = {}
        self.event_memory = [] # Rolling buffer of (embedding, label)
        self.prev_emb = None
        self.prev_label = None
        self.total_processed = 0

    def reset(self):
        """Resets intelligence state for a new mission batch (Bit-Perfect)."""
        self.class_counts = {}
        self.event_memory = []
        self.total_processed = 0
        self.prev_emb = None
        self.prev_label = None
        print("[ADAPTIVE] Intelligence state reset.")

    def process(self, embedding, label, confidence):
        """
        Final Hardening V2: Purely calibrated adaptive logic.
        """
        self.total_processed += 1
        
        # 1. CHANGE SCORE (1 - cosine similarity)
        change_score = 0.0
        if self.prev_emb is not None:
            e1 = embedding.flatten()
            e2 = self.prev_emb.flatten()
            sim = np.dot(e1, e2) / (np.linalg.norm(e1) * np.linalg.norm(e2) + 1e-8)
            change_score = 1.0 - float(sim)
        
        self.prev_emb = embedding

        # 2. NOVELTY SCORE (Distance to memory)
        novelty_score = 1.0
        if self.event_memory:
            # Simple centroid distance for efficiency
            mem_embs = [m[0].flatten() for m in self.event_memory]
            centroid = np.mean(mem_embs, axis=0)
            e_flat = embedding.flatten()
            e_norm = np.linalg.norm(e_flat)
            c_norm = np.linalg.norm(centroid)
            sim_mem = np.dot(e_flat, centroid) / (e_norm * c_norm + 1e-8)
            novelty_score = 1.0 - float(sim_mem)

        # 3. CLASS FREQUENCY (Dual-Condition Rarity)
        self.class_counts[label] = self.class_counts.get(label, 0) + 1
        
        # Rarity Condition: High Novelty AND Low Frequency (< 10% of recent events)
        freq_ratio = self.class_counts[label] / self.total_processed
        rarity_condition = (novelty_score > 0.85) and (freq_ratio < 0.1)
        
        # 4. PRIORITY SCORING (Strict Standard)
        # priority = 0.4 * conf + 0.3 * change + 0.3 * novelty
        priority = (0.4 * confidence) + (0.3 * change_score) + (0.3 * novelty_score)
        
        # ELITE ADAPTIVE FIX: High-Confidence Pass-Through
        # If the model is extremely certain, we MUST send the data regardless of novelty.
        # This prevents "telemetry silence" on stable targets.
        is_high_conf_pass = confidence > 0.80
        if is_high_conf_pass:
            priority = max(priority, 0.75) # Force to HIGH or NOMINAL band
        
        # Small controlled boost for TRUE rare events
        if rarity_condition:
            priority += 0.05
            
        priority = min(1.0, max(0.0, priority))

        # 5. DECISION LOGIC (Production Alignment)
        if label == "uncertain" or confidence < 0.4:
            decision = "REVIEW"
            status = "uncertain"
        elif priority > 0.70: # Standard Priority Threshold
            decision = "SEND_HIGH"
            status = "high"
        elif priority > 0.40: # Nominal Priority Threshold
            decision = "SEND_LOW"
            status = "nominal"
        else:
            decision = "DISCARD"
            status = "low_confidence"

        # Update Event Memory (Rolling)
        self.event_memory.append((embedding, label))
        if len(self.event_memory) > self.memory_size:
            self.event_memory.pop(0)

        return {
            "label": label,
            "confidence": round(float(confidence), 4),
            "priority": round(float(priority), 4),
            "decision": decision,
            "status": status,
            "diagnostics": {
                "change_score": round(float(change_score), 4),
                "novelty_score": round(float(novelty_score), 4),
                "rarity_flag": rarity_condition,
                "class_frequency": round(float(freq_ratio), 4)
            }
        }
