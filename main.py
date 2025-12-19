from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse, RedirectResponse
import shutil
import os
import uuid
import logging
from core.analyzer import PoultryAnalyzer

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Poultry Video Analysis API")

# Initialize Analyzer (Load model once at startup)
# In production, we might want to do this lazily or in a lifespan event, but global is fine for prototype.
try:
    analyzer = PoultryAnalyzer() # Defaults to 'yolov8n.pt' or similar if available, or imports custom logic
except Exception as e:
    logger.error(f"Failed to load analyzer model: {e}")
    analyzer = None

@app.get("/")
async def root():
    """Redirect to API documentation."""
    return RedirectResponse(url="/docs")

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    if analyzer is None:
        return JSONResponse(status_code=503, content={"status": "error", "message": "Model not loaded"})
    return {"status": "ok"}

@app.post("/analyze_video")
async def analyze_video(
    file: UploadFile = File(...),
    conf_thresh: float = Form(0.3),
    iou_thresh: float = Form(0.5)
):
    """
    Analyze an uploaded video file.
    """
    if analyzer is None:
        raise HTTPException(status_code=503, detail="Analyzer service unavailable")

    # Create temp directory for processing
    job_id = str(uuid.uuid4())
    temp_dir = f"temp_{job_id}"
    os.makedirs(temp_dir, exist_ok=True)
    
    video_path = os.path.join(temp_dir, file.filename)
    output_video_path = os.path.join(temp_dir, f"annotated_{file.filename}")

    try:
        # Save uploaded file
        with open(video_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        logger.info(f"Video saved to {video_path}. Starting analysis...")
        
        # Run analysis (Synchronous for prototype)
        results = analyzer.analyze_video(
            video_path=video_path,
            output_path=output_video_path,
            conf_thresh=conf_thresh,
            iou_thresh=iou_thresh
        )
        
        # Add artifact path to results
        # In a real API, we would upload this to S3 or serve it via a static mount.
        # Here we return the local path.
        results["artifacts"] = {
            "annotated_video": os.path.abspath(output_video_path),
            "original_video": os.path.abspath(video_path)
        }
        
        return results

    except Exception as e:
        logger.error(f"Error processing video: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    # Note: We are NOT cleaning up temp_dir immediately so the user can inspect artifacts.
    # In production, use a background task to clean up.

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
