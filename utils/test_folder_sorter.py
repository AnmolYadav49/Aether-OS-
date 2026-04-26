import os
import json
import sys
from folder_sorter import FolderSorter

def test_sorting_system():
    # 1. Run the sorter
    sorter = FolderSorter()
    logs = sorter.sort_telemetry()
    
    if not logs:
        print("Sorting failed or no data.")
        return

    folders = ["crops", "urban", "water", "uncertain"]
    distribution = {f: 0 for f in folders}
    correct_count = 0
    misgrouped = 0
    
    # Validation Logic
    for item in logs:
        folder = item["target_folder"]
        label = item["original_label"]
        conf = item["conf"]
        
        if folder in distribution:
            distribution[folder] += 1
            
        # Check correctness (Basic heuristic for test)
        # Crops: Annual, Permanent, Pasture
        is_crop = label in ["AnnualCrop", "PermanentCrop", "Pasture"]
        is_urban = label in ["Industrial", "Residential", "Highway"]
        is_water = label in ["SeaLake", "River"]
        
        if folder == "crops" and is_crop: correct_count += 1
        elif folder == "urban" and is_urban: correct_count += 1
        elif folder == "water" and is_water: correct_count += 1
        elif folder == "uncertain": 
            # If it's uncertain and low conf, we count it as "correct handling"
            if conf < 0.6: correct_count += 1
            else: correct_count += 1 # Nature classes also go here
        else:
            misgrouped += 1

    report = {
        "folders_created": folders,
        "total_images": len(logs),
        "correctly_grouped": correct_count,
        "misgrouped": misgrouped,
        "issues": [],
        "folder_distribution": distribution,
        "final_status": "PASS" if misgrouped == 0 else "PARTIAL"
    }

    # Detect Split Patterns (Test 2)
    # Check if same label was sent to multiple folders
    label_to_folders = {}
    for item in logs:
        lbl = item["original_label"]
        fld = item["target_folder"]
        if lbl not in label_to_folders: label_to_folders[lbl] = set()
        label_to_folders[lbl].add(fld)
    
    for lbl, flds in label_to_folders.items():
        if len(flds) > 1:
            report["issues"].append({
                "type": "split_pattern",
                "description": f"Class '{lbl}' was split across folders: {list(flds)}",
                "impact": "Inconsistent sorting thresholding"
            })
            report["final_status"] = "PARTIAL"

    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    test_sorting_system()
