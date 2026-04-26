import os
import json
import io
import zipfile
import asyncio
from fastapi import FastAPI, BackgroundTasks, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import Optional

# Import the inference script we just refactored
from orbital_inference_eurosat import run_eurosat_demo

app = FastAPI(title="OLCA-1 Mission Control API", description="Local Inference API for Orbital ML Dashboard")

# Fix CORS so the React frontend on localhost:5173 can fetch freely
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class RunAnalysisRequest(BaseModel):
    dataset_path: Optional[str] = None
    model_path: Optional[str] = None
    scaler_path: Optional[str] = None
    experimental_mode: Optional[bool] = None
    adaptive_mode: Optional[bool] = None

# Global state to inform the React UI if we're actively running an inference batch
analysis_status = {
    "status": "ready",   # ready | running | failed | complete
    "last_error": None,
    "dataset_path": None  # stored after a successful run so /preview-image can use it
}

@app.get("/health")
def health_check():
    """Health endpoint polled by the React frontend every 3 seconds."""
    state = analysis_status["status"]
    return {
        "status": "online",
        "model": "Random Forest (EuroSAT)",
        "analysis_state": state  # ready | running | complete | failed
    }


@app.post("/run-analysis")
def trigger_analysis(request_data: RunAnalysisRequest):
    if analysis_status["status"] == "running":
        return {"status": "error", "message": "Analysis is already running in the background. Please wait."}
        
    try:
        analysis_status["status"] = "running"
        analysis_status["last_error"] = None
        
        # Inject properties into the environment so the pipeline naturally picks them up
        if request_data.model_path:
            os.environ["MODEL_PATH"] = request_data.model_path
        if request_data.scaler_path:
            os.environ["SCALER_PATH"] = request_data.scaler_path
        if request_data.experimental_mode is not None:
            os.environ["EXPERIMENTAL_MODE"] = str(request_data.experimental_mode)
        if request_data.adaptive_mode is not None:
            os.environ["ADAPTIVE_MODE"] = str(request_data.adaptive_mode)
            
        base_dir = os.path.dirname(os.path.abspath(__file__))
        
        # Determine dataset path logic
        target_dataset = base_dir + "/EuroSAT_MS/EuroSAT_MS"
        if request_data.dataset_path:
            target_dataset = request_data.dataset_path
            
        if not os.path.exists(target_dataset):
            raise HTTPException(status_code=400, detail=f"Dataset path does not exist: {target_dataset}")
            
        # Target output JSON path
        out_path = os.path.join(base_dir, "data", "eurosat_downlink.json")
        
        # Execute the heavy lifting pipeline strictly
        packet = run_eurosat_demo(base_path=target_dataset, output_path=out_path)

        # Store resolved dataset path for use by /preview-image
        analysis_status["dataset_path"] = target_dataset
        print(f"[RUN-ANALYSIS] Stored dataset_path = {target_dataset}")

        analysis_status["status"] = "ready"
        return {
            "status": "success", 
            "message": "Analytics Pipeline executed natively.",
            "packet": packet
        }
    except HTTPException as h:
        analysis_status["status"] = "failed"
        analysis_status["last_error"] = h.detail
        raise h
    except Exception as e:
        analysis_status["status"] = "failed"
        analysis_status["last_error"] = str(e)
        print(f"[FASTAPI] Inference Failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

def _get_results_file():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(base_dir, "data", "eurosat_downlink.json")
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Downlink JSON map not found. Try running an analysis first.")
    with open(path, "r") as f:
        return json.load(f)

@app.get("/results")
def get_full_results():
    return _get_results_file()

@app.get("/results/summary")
def get_results_summary():
    data = _get_results_file()
    return {
        "analytics": data.get("analytics", {}),
        "downlink_size_kb": data.get("downlink_size_kb", 0),
        "imagery_size_mb_saved": data.get("imagery_size_mb_saved", 0),
        "mode": data.get("mode", "UNKNOWN"),
        "timestamp": data.get("timestamp", "")
    }


@app.post("/run-audit")
def run_audit_endpoint():
    """Runs the deep audit engine on eurosat_downlink.json and saves the report."""
    base_dir  = os.path.dirname(os.path.abspath(__file__))
    json_path = os.path.join(base_dir, "data", "eurosat_downlink.json")
    out_path  = os.path.join(base_dir, "data", "system_audit_report.json")

    if not os.path.exists(json_path):
        raise HTTPException(status_code=404, detail="Run the pipeline first — eurosat_downlink.json not found.")

    try:
        from audit_verification import run_audit, load_json
        downlink = load_json(json_path)
        report   = run_audit(downlink)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(report, f, indent=2)
        print(f"[AUDIT] Verdict: {report['final_verdict']} | Issues: {report['issue_summary']}")
        return report
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Audit failed: {e}")


@app.get("/audit-report")
def get_audit_report():
    """Returns the latest system_audit_report.json."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.join(base_dir, "data", "system_audit_report.json")
    if not os.path.exists(out_path):
        raise HTTPException(status_code=404, detail="No audit report found. Run POST /run-audit first.")
    with open(out_path, "r") as f:
        return json.load(f)

@app.get("/preview-image")
def preview_image(class_name: str, sample: str):
    """
    Converts a real .tif satellite image to PNG and streams it back.
    Security: class_name + sample validated against eurosat_downlink.json results.
    """
    import re
    import rasterio
    import numpy as np
    from PIL import Image as PILImage

    # ── Sanitize input ────────────────────────────────────────────────────
    if '..' in class_name or '/' in class_name or '\\' in class_name:
        raise HTTPException(status_code=400, detail="Invalid class_name: path traversal not allowed.")
    if '..' in sample or '/' in sample or '\\' in sample:
        raise HTTPException(status_code=400, detail="Invalid sample: path traversal not allowed.")
    if not re.match(r'^[\w\-. ]+$', class_name) or not re.match(r'^[\w\-.]+$', sample):
        raise HTTPException(status_code=400, detail="Invalid characters in class_name or sample.")

    base_dir = os.path.dirname(os.path.abspath(__file__))
    print(f"[PREVIEW] base_dir={base_dir}")
    print(f"[PREVIEW] class_name={class_name!r}  sample={sample!r}")

    # ── Validate against known results ────────────────────────────────────
    json_path = os.path.join(base_dir, "data", "eurosat_downlink.json")
    if os.path.exists(json_path):
        with open(json_path, "r") as f:
            data = json.load(f)
        known = {(r.get("class", ""), r.get("sample", "")) for r in data.get("results", [])}
        print(f"[PREVIEW] known set size={len(known)}, lookup=({class_name!r},{sample!r}), found={( class_name, sample) in known}")
        if (class_name, sample) not in known:
            raise HTTPException(
                status_code=404,
                detail={
                    "message": "Image not in current telemetry results.",
                    "class": class_name,
                    "sample": sample,
                    "hint": "Run the pipeline first, then preview."
                }
            )
    else:
        print(f"[PREVIEW] WARNING: No eurosat_downlink.json found at {json_path} — skipping security check")

    # ── Build search roots ────────────────────────────────────────────────
    # Priority 1: path stored from last run-analysis call
    # Priority 2: default relative to backend
    stored_path = analysis_status.get("dataset_path")
    search_roots = []
    if stored_path:
        search_roots.append(stored_path)
    # Always add standard defaults
    search_roots += [
        os.path.join(base_dir, "EuroSAT_MS", "EuroSAT_MS"),
        os.path.join(base_dir, "EuroSAT_MS"),
    ]
    print(f"[PREVIEW] search_roots={search_roots}")

    # ── Exact path search ─────────────────────────────────────────────────
    img_path = None
    attempted = []
    for root in search_roots:
        candidate = os.path.join(root, class_name, sample)
        attempted.append(candidate)
        print(f"[PREVIEW] Trying: {candidate}  exists={os.path.exists(candidate)}")
        if os.path.exists(candidate):
            img_path = candidate
            break

    # ── Recursive fallback within known roots ─────────────────────────────
    if not img_path:
        print(f"[PREVIEW] Exact match not found — trying recursive os.walk")
        for root in search_roots:
            if not os.path.isdir(root):
                continue
            for dirpath, _, files in os.walk(root):
                if sample in files:
                    img_path = os.path.join(dirpath, sample)
                    print(f"[PREVIEW] Found via walk: {img_path}")
                    break
            if img_path:
                break

    if not img_path:
        raise HTTPException(
            status_code=404,
            detail={
                "message": f"Image file not found on disk.",
                "class": class_name,
                "sample": sample,
                "stored_dataset_path": stored_path,
                "attempted_paths": attempted,
            }
        )

    print(f"[PREVIEW] Opening image: {img_path}")
    try:
        with rasterio.open(img_path) as src:
            n_bands = src.count
            print(f"[PREVIEW] bands={n_bands} size={src.width}x{src.height} dtype={src.dtypes[0]}")
            # EuroSAT MS Sentinel-2: bands 4,3,2 = R,G,B (1-indexed)
            if n_bands >= 4:
                r = src.read(4).astype(np.float32)
                g = src.read(3).astype(np.float32)
                b = src.read(2).astype(np.float32)
            elif n_bands >= 3:
                r = src.read(1).astype(np.float32)
                g = src.read(2).astype(np.float32)
                b = src.read(3).astype(np.float32)
            else:
                gray = src.read(1).astype(np.float32)
                r = g = b = gray

        def norm(band: np.ndarray) -> np.ndarray:
            lo, hi = np.percentile(band, 2), np.percentile(band, 98)
            if hi == lo:
                return np.zeros_like(band, dtype=np.uint8)
            return np.clip((band - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)

        rgb = np.stack([norm(r), norm(g), norm(b)], axis=-1)
        # Scale 4× for visibility (64×64 → 256×256)
        pil_img = PILImage.fromarray(rgb, mode="RGB").resize(
            (rgb.shape[1] * 4, rgb.shape[0] * 4), PILImage.NEAREST
        )
        buf = io.BytesIO()
        pil_img.save(buf, format="PNG")
        buf.seek(0)
        print(f"[PREVIEW] Sending PNG ({buf.getbuffer().nbytes} bytes)")
        return StreamingResponse(buf, media_type="image/png",
                                 headers={"Cache-Control": "max-age=300"})

    except Exception as e:
        print(f"[PREVIEW] Conversion error: {e}")
        raise HTTPException(status_code=500, detail=f"Image conversion failed: {e}")


@app.get("/download-sorted-images")
def download_sorted_images():
    """
    Reads eurosat_downlink.json results[] (already sorted by the Python pipeline
    by original.confidence descending) and returns a sorted_images.zip where:
    - Each filename is prefixed: 001_conf-0.97_ClassName_sample.tif
    - sorted_manifest.json lists full telemetry metadata per image
    - missing_files.txt lists any images not found on disk
    """
    base_dir = os.path.dirname(os.path.abspath(__file__))
    json_path = os.path.join(base_dir, "data", "eurosat_downlink.json")

    if not os.path.exists(json_path):
        raise HTTPException(
            status_code=404,
            detail="Downlink JSON not found. Run the pipeline first."
        )

    with open(json_path, "r") as f:
        data = json.load(f)

    results = data.get("results", [])
    if not results:
        raise HTTPException(status_code=404, detail="No results found in downlink JSON.")

    # Possible dataset root locations
    dataset_roots = [
        os.path.join(base_dir, "EuroSAT_MS", "EuroSAT_MS"),
        os.path.join(base_dir, "EuroSAT_MS"),
    ]

    zip_buffer = io.BytesIO()
    missing: list[str] = []
    manifest: list[dict] = []

    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        for idx, result in enumerate(results, start=1):
            class_name  = result.get("class", "Unknown")
            sample      = result.get("sample", "")
            orig_conf   = result.get("original", {}).get("confidence", 0.0)
            final_label = result.get("final", {}).get("label", "—")
            final_conf  = result.get("final", {}).get("confidence", 0.0)
            orig_label  = result.get("original", {}).get("label", "—")
            is_correct  = result.get("is_correct")

            conf_str   = f"{orig_conf:.2f}"
            zip_fname  = f"{idx:03d}_conf-{conf_str}_{class_name}_{sample}"

            source_path = "NOT FOUND"
            found = False
            for root in dataset_roots:
                candidate = os.path.join(root, class_name, sample)
                if os.path.exists(candidate):
                    zf.write(candidate, zip_fname)
                    source_path = candidate
                    found = True
                    break

            manifest.append({
                "rank": idx,
                "class": class_name,
                "sample": sample,
                "original_label": orig_label,
                "original_confidence": orig_conf,
                "final_label": final_label,
                "final_confidence": final_conf,
                "is_correct": is_correct,
                "source_path": source_path,
                "zip_filename": zip_fname,
                "found": found
            })

            if not found:
                missing.append(f"{zip_fname}  [NOT FOUND in dataset folder]")

        # Always include manifest
        zf.writestr("sorted_manifest.json", json.dumps(manifest, indent=2))

        if missing:
            zf.writestr("missing_files.txt", "\n".join(missing))

    zip_buffer.seek(0)
    return StreamingResponse(
        zip_buffer,
        media_type="application/zip",
        headers={"Content-Disposition": "attachment; filename=sorted_images.zip"}
    )


if __name__ == "__main__":
    import uvicorn
    # Execute natively via python backend_main.py
    uvicorn.run("backend_main:app", host="0.0.0.0", port=8000, reload=True)
