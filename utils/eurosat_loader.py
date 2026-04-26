import os
import numpy as np
try:
    import tifffile
except ImportError:
    tifffile = None

class EuroSATLoader:
    def __init__(self, base_path):
        self.base_path = base_path
        self.classes = [d for d in os.listdir(base_path) if os.path.isdir(os.path.join(base_path, d))]
        print(f"[LOADER] Initialized EuroSATLoader with {len(self.classes)} classes.")

    def get_sample(self, class_name, index=0):
        class_dir = os.path.join(self.base_path, class_name)
        if not os.path.exists(class_dir):
            return None
        
        files = [f for f in os.listdir(class_dir) if f.endswith('.tif')]
        if index >= len(files):
            return None
        
        file_path = os.path.join(class_dir, files[index])
        
        if tifffile:
            # EuroSAT_MS has 13 bands (B01-B12 + B8A)
            data = tifffile.imread(file_path)
            # data shape: (64, 64, 13)
            return data, file_path
        else:
            # Fallback for mock if tifffile not available
            return np.random.rand(64, 64, 13), file_path

    def get_all_classes(self):
        return self.classes

class UniversalLoader:
    """Loads any image from a flat folder regardless of class structure."""
    def __init__(self, folder_path):
        self.folder_path = folder_path
        self.valid_exts = ('.tif', '.jpg', '.jpeg', '.png')
        self.files = []
        
        # Recursive discovery (Mission industrial-scale data)
        for root, _, filenames in os.walk(folder_path):
            for f in filenames:
                if f.lower().endswith(self.valid_exts):
                    abs_path = os.path.join(root, f)
                    rel_path = os.path.relpath(abs_path, folder_path)
                    self.files.append(rel_path)
                    
        print(f"[LOADER] Initialized UniversalLoader with {len(self.files)} images (recursive rel-paths).")

    def get_image_at(self, index):
        if index >= len(self.files):
            return None
        file_path = os.path.join(self.folder_path, self.files[index])
        
        try:
            if file_path.lower().endswith('.tif') and tifffile:
                data = tifffile.imread(file_path)
            else:
                # Use PIL for standard images
                from PIL import Image
                img = Image.open(file_path).convert('RGB')
                data = np.array(img)
            return data, file_path
        except Exception as e:
            print(f"[LOADER] Error loading {file_path}: {e}")
            return None

    def __len__(self):
        return len(self.files)

if __name__ == "__main__":
    # Test loader
    base = "c:/Users/Anmol Yadav/Desktop/Projects/space-hackathon/EuroSAT_MS/EuroSAT_MS"
    if os.path.exists(base):
        loader = EuroSATLoader(base)
        sample, path = loader.get_sample("Forest", 0)
        if sample is not None:
            print(f"Loaded sample {path} with shape {sample.shape}")
