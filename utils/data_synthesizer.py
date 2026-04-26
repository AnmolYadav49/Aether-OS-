import numpy as np
import os
import json

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.bool_):
            return bool(obj)
        return super(NumpyEncoder, self).default(obj)

def generate_synthetic_modality(shape, mean, std, noise_level=0.1):
    return np.random.normal(mean, std, shape) + np.random.normal(0, noise_level, shape)

def create_scenario(output_dir, scenario_name="wildfire_01", intensity=1.0, cloudy=False):
    os.makedirs(output_dir, exist_ok=True)
    shape = (256, 256)
    
    # 1. SAR signal (Sentinel-1)
    sar_grd = generate_synthetic_modality(shape, 0.2, 0.05)
    fire_mask = np.zeros(shape)
    if intensity > 0:
        fire_mask[100:150, 110:160] = 1.0 
        sar_grd += fire_mask * 0.8 * intensity
    
    # 2. Optical (Sentinel-2)
    optical_rgb = np.zeros((3, 256, 256))
    optical_rgb[0] = generate_synthetic_modality(shape, 0.4, 0.1) # R
    optical_rgb[1] = generate_synthetic_modality(shape, 0.4, 0.1) # G
    optical_rgb[2] = generate_synthetic_modality(shape, 0.3, 0.1) # B
    
    if cloudy or intensity > 0:
        # Add smoke/clouds (grey/white)
        optical_rgb[:, 120:180, 130:190] += 0.5
    
    # 3. NDVI
    ndvi = generate_synthetic_modality(shape, 0.6, 0.1)
    if intensity > 0:
        ndvi[100:150, 110:160] -= 0.5 * intensity
    
    data = {
        "sar_grd": sar_grd.tolist(),
        "optical_rgb": optical_rgb.tolist(),
        "ndvi": ndvi.tolist(),
        "metadata": {
            "scenario": scenario_name,
            "coords": [45.123, -122.456],
            "timestamp": "2026-04-25T01:21:44Z"
        }
    }
    
    file_path = os.path.join(output_dir, f"{scenario_name}.json")
    with open(file_path, "w") as f:
        json.dump(data, f, cls=NumpyEncoder)
    
    print(f"Generated synthetic scenario: {file_path} (Intensity: {intensity}, Cloudy: {cloudy})")
    return file_path

if __name__ == "__main__":
    # Create a real fire
    create_scenario("c:/Users/Anmol Yadav/Desktop/Projects/space-hackathon/data", "wildfire_01", intensity=1.0)
    # Create a false alarm (clouds but no SAR heat)
    create_scenario("c:/Users/Anmol Yadav/Desktop/Projects/space-hackathon/data", "clouds_only", intensity=0.0, cloudy=True)
