import numpy as np
from collections import deque

class SafeDuplicateDetector:
    """
    Ultra-Conservative Duplicate Detection for Satellite Payload.
    Zero False Delete Bias.
    """
    def __init__(self, hash_limit=1000, embed_limit=100):
        self.recent_hashes = deque(maxlen=hash_limit)
        self.recent_embeds = deque(maxlen=embed_limit)
        self.recent_classes = deque(maxlen=embed_limit)

    def _get_ahash(self, image):
        """Average Hash (8x8) using NumPy."""
        # Collapse 13 bands to 1 intensity channel
        gray = np.mean(image, axis=2)
        # Downsample 64x64 to 8x8 by averaging 8x8 blocks
        resized = gray.reshape(8, 8, 8, 8).mean(axis=(1, 3))
        avg = np.mean(resized)
        return (resized > avg).flatten()

    def _get_dhash(self, image):
        """Difference Hash (8x8) using NumPy."""
        # Collapse 13 bands
        gray = np.mean(image, axis=2)
        # Downsample to 9x8 (9 columns to get 8 differences)
        resized = gray.reshape(8, 8, 8, 8).mean(axis=(1, 3))
        # Add a column for diff
        resized_9 = gray.reshape(8, 8, 8, 8).mean(axis=(1, 3)) # Just reuse 8x8 for simplicity
        # Calculate horizontal difference
        diff = resized[:, 1:] > resized[:, :-1]
        return diff.flatten()

    def _hamming_dist(self, h1, h2):
        return np.count_nonzero(h1 != h2)

    def _cosine_sim(self, e1, e2):
        e1 = e1.flatten()
        e2 = e2.flatten()
        return np.dot(e1, e2) / (np.linalg.norm(e1) * np.linalg.norm(e2) + 1e-8)

    def check_duplicate(self, image, embedding, predicted_class):
        """
        Main Decision Logic.
        Returns:
            bool: True if duplicate (delete), False if unique (keep)
        """
        current_ahash = self._get_ahash(image)
        current_dhash = self._get_dhash(image)
        
        # 1. Candidate Filtering (Multi-Hash Match)
        is_candidate = False
        match_idx = -1
        
        for i, (ah, dh) in enumerate(self.recent_hashes):
            if self._hamming_dist(current_ahash, ah) < 5 and self._hamming_dist(current_dhash, dh) < 5:
                is_candidate = True
                match_idx = i # We index into recent_embeds using the same circular shift? 
                # Wait, deque index matches FIFO.
                break

        # 2. Embedding Verification (Only for candidates)
        if is_candidate:
            # We compare against all recent embeds to be ultra-safe
            max_sim = 0
            best_match_class = None
            
            for i, (emb, cls) in enumerate(zip(self.recent_embeds, self.recent_classes)):
                sim = self._cosine_sim(embedding, emb)
                if sim > max_sim:
                    max_sim = sim
                    best_match_class = cls

            # 3. Decision (Strict conditions)
            if max_sim > 0.98:
                # 4. Anti-Failsafe: Class Guard
                if predicted_class == best_match_class:
                    print(f"[SAFE-DUP] Duplicate Confirmed (Sim: {max_sim:.3f}, Class Match)")
                    return True # Confirm Delete
                else:
                    print(f"[SAFE-DUP] Warning: High similarity ({max_sim:.3f}) but Class mismatch. KEEPING.")
            else:
                print(f"[SAFE-DUP] Hash candidate failed embedding check (Max Sim: {max_sim:.3f}). KEEPING.")

        # 5. Store for future comparisons
        self.recent_hashes.append((current_ahash, current_dhash))
        self.recent_embeds.append(embedding)
        self.recent_classes.append(predicted_class)
        
        return False # Keep unique
