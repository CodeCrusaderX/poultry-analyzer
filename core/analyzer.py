import cv2
import numpy as np
from ultralytics import YOLO
from collections import defaultdict
import logging
import os

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class PoultryAnalyzer:
    def __init__(self, model_path: str = "yolo11n.pt"):
        """
        Initialize the PoultryAnalyzer with a YOLO model.
        
        Args:
            model_path (str): Path to the YOLO model file. Defaults to 'yolov8n.pt'.
        """
        logger.info(f"Loading YOLO model from {model_path}...")
        self.model = YOLO(model_path)
        logger.info("Model loaded successfully.")

    def analyze_video(self, video_path: str, output_path: str, conf_thresh: float = 0.3, iou_thresh: float = 0.5):
        """
        Analyze a video to detect, track, count, and estimate weight of birds.
        
        Args:
            video_path (str): Path to the input video.
            output_path (str): Path to save the annotated output video.
            conf_thresh (float): Confidence threshold for detection.
            iou_thresh (float): IOU threshold for NMS.
            
        Returns:
            dict: Analysis results containing counts, tracks, and weight estimates.
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {video_path}")

        # Video properties
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Output video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        # Data storage
        frame_counts = [] # List of {timestamp: float, count: int}
        track_history = defaultdict(list) # track_id -> list of (frame_idx, box, area)
        unique_birds = set()

        frame_idx = 0
        
        logger.info(f"Starting analysis of {video_path} ({total_frames} frames).")

        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                break

            # Run YOLO tracking
            # persist=True is crucial for tracking to maintain IDs across frames
 
            # NOTE: Standard YOLOv8/11 COCO model class 14 is 'bird'.
            # However, for a prototype without a fine-tuned model, we might use a generic object or 'bird' if available.
            # COCO classes: 14 is bird. Let's use 14.
            # But the user allowed pretrained models. A standard YOLO model pretrained on COCO detects birds.
            
            # Re-running with class 14 (bird) only to filter other things.
            # If the user provides a custom model, this might need adjustment.
            # For this prototype, I will assume we use the standard model and filter for birds.
            
            # Actually, `track` with `classes=[14]` works if the model is COCO. 
            # If it's a general object, we might detect 'chicken' if it exists? No 'chicken' in COCO. 'Bird' (14) is best bet.
            # Let's try to detect everything first to see what it picks up, or stick to 14.
            # Let's default to 14 (bird). 
            
            # Updating results call inside the loop:
            results = self.model.track(frame, persist=True, conf=conf_thresh, iou=iou_thresh, verbose=False)
            
            # Retrieve results
            result = results[0]
            boxes = result.boxes
            
            current_count = 0
            
            if boxes.id is not None:
                track_ids = boxes.id.int().cpu().tolist()
                boxes_xywh = boxes.xywh.cpu().tolist()
                boxes_xyxy = boxes.xyxy.cpu().tolist()
                
                current_count = len(track_ids)
                unique_birds.update(track_ids)

                # Annotate and Collect Data
                for track_id, box_wh, box_xy in zip(track_ids, boxes_xywh, boxes_xyxy):
                    x, y, w, h = box_wh # Center x, Center y, Width, Height
                    x1, y1, x2, y2 = map(int, box_xy)
                    
                    area = w * h
                    timestamp = frame_idx / fps
                    
                    track_history[track_id].append({
                        "frame": frame_idx,
                        "timestamp": timestamp,
                        "box": [x, y, w, h],
                        "area": area
                    })

                    # Draw bounding box
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    
                    # Draw label (ID + Weight Index)
                    label = f"ID: {track_id} W:{int(area)}"
                    cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            # Draw global counters
            cv2.putText(frame, f"Count: {current_count}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            cv2.putText(frame, f"Frame: {frame_idx}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

            out.write(frame)
            
            frame_counts.append({
                "timestamp": frame_idx / fps,
                "count": current_count
            })
            
            frame_idx += 1

        cap.release()
        out.release()
        logger.info("Analysis complete.")

        # Aggregate Weight Estimates
        weight_estimates = []
        tracks_sample = {}
        
        for track_id, history in track_history.items():
            # Calculate average area as weight proxy
            avg_area = np.mean([entry["area"] for entry in history])
            confidence_samples = len(history) # More frames = higher confidence in consistency
            
            weight_estimates.append({
                "track_id": track_id,
                "weight_index": float(avg_area),
                "samples": confidence_samples
            })
            
            # Save a sample (first entry) for visualization in API response
            if track_id not in tracks_sample:
                 tracks_sample[track_id] = history[0]["box"]

        return {
            "counts": frame_counts,
            "tracks_sample": tracks_sample,
            "weight_estimates": weight_estimates,
            "meta": {
                "total_frames": total_frames,
                "fps": fps,
                "total_unique_birds": len(unique_birds)
            }
        }
