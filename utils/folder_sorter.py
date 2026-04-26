import os
import json
import shutil

class FolderSorter:
    """
    Experimental Folder Sorting System.
    Categorizes satellite imagery into semantic groups based on telemetry.
    """
    def __init__(self, downlink_json="data/eurosat_downlink.json", output_dir="data/sorted_output"):
        self.downlink_path = downlink_json
        self.output_dir = output_dir
        self.mapping = {
            "AnnualCrop": "crops",
            "PermanentCrop": "crops",
            "Pasture": "crops",
            "Industrial": "urban",
            "Residential": "urban",
            "Highway": "urban",
            "SeaLake": "water",
            "River": "water",
            # Forest and HerbaceousVegetation will be grouped into 'nature' or 'uncertain' 
            # for this specific 4-folder test requirement.
            "Forest": "uncertain", # Outside core requirement categories
            "HerbaceousVegetation": "uncertain"
        }

    def sort_telemetry(self):
        if not os.path.exists(self.downlink_path):
            print(f"Error: {self.downlink_path} not found.")
            return

        with open(self.downlink_path, "r") as f:
            data = json.load(f)

        analytics = data.get("analytics", {}).get("class_distribution", {})
        
        # Ensure base output dir
        if os.path.exists(self.output_dir):
            shutil.rmtree(self.output_dir)
        os.makedirs(self.output_dir)
        
        folders = ["crops", "urban", "water", "uncertain"]
        for f in folders:
            os.makedirs(os.path.join(self.output_dir, f))

        sorting_log = []

        for class_key, result in analytics.items():
            # Decision Logic
            original_label = result.get("original", {}).get("label")
            original_conf = result.get("original", {}).get("confidence", 0)
            exp_status = result.get("experimental", {}).get("status", "")
            
            target_folder = "uncertain"
            
            # Confidence/Status Gate
            if original_conf >= 0.5 and exp_status != "uncertain":
                target_folder = self.mapping.get(original_label, "uncertain")
            
            # Special case for the "Highway -> AnnualCrop" ambiguity
            if original_label == "AnnualCrop" and original_conf < 0.5:
                target_folder = "uncertain"

            sample_name = result.get("sample", "unknown.tif")
            
            # Simulated "saving" of the image to the folder
            out_file = os.path.join(self.output_dir, target_folder, sample_name)
            with open(out_file, "w") as f:
                f.write(f"Metadata for {sample_name}: {json.dumps(result)}")
            
            sorting_log.append({
                "sample": sample_name,
                "original_label": original_label,
                "target_folder": target_folder,
                "conf": original_conf
            })

        print(f"[SORTER] Sorting complete. {len(sorting_log)} images organized into {self.output_dir}")
        return sorting_log

if __name__ == "__main__":
    sorter = FolderSorter()
    sorter.sort_telemetry()
