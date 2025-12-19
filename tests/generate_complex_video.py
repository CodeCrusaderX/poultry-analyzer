import cv2
import numpy as np
import os
import random

def generate_complex_video(output_path="complex_test_video.mp4", duration=5, fps=30, 
                         bg_path="farm_background.png", bird_path="bird.png"):
    
    # Load Background
    bg_img = cv2.imread(bg_path)
    if bg_img is None:
        raise ValueError(f"Could not load background {bg_path}")
    
    height, width, _ = bg_img.shape
    
    # Load Bird
    bird_img = cv2.imread(bird_path)
    if bird_img is None:
        # If bird image missing, create a white rectangle proxy
        print(f"Warning: {bird_path} not found. Using proxy.")
        bird_img = np.zeros((100, 100, 3), dtype=np.uint8)
        bird_img.fill(255)
    
    # Resize bird to reasonable scale relative to background
    b_h, b_w = bird_img.shape[:2]
    scale = 0.15 * height / b_h 
    new_w, new_h = int(b_w * scale), int(b_h * scale)
    bird_img = cv2.resize(bird_img, (new_w, new_h))
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    frames = duration * fps
    
    # Create multiple birds with random paths
    birds = []
    for _ in range(5):
        start_x = random.randint(0, width - new_w)
        start_y = random.randint(int(height/2), height - new_h) # Keep on ground (bottom half)
        end_x = random.randint(0, width - new_w)
        end_y = random.randint(int(height/2), height - new_h)
        speed = random.uniform(0.5, 2.0)
        birds.append({
            "start": (start_x, start_y),
            "end": (end_x, end_y),
            "curr": [float(start_x), float(start_y)],
            "step": [(end_x - start_x)/frames, (end_y - start_y)/frames]
        })

    print(f"Generating video with resolution {width}x{height} for {frames} frames...")

    for i in range(frames):
        frame = bg_img.copy()
        
        for bird in birds:
            # Update position
            bird["curr"][0] += bird["step"][0]
            bird["curr"][1] += bird["step"][1]
            
            x, y = int(bird["curr"][0]), int(bird["curr"][1])
            
            # Draw bird
            # Simple overlay (no alpha blending for speed, just replace pixels)
            # Ensure bounds
            if 0 <= y < height - new_h and 0 <= x < width - new_w:
                frame[y:y+new_h, x:x+new_w] = bird_img
        
        out.write(frame)
        
    out.release()
    print(f"Generated {output_path}")

if __name__ == "__main__":
    # Absolute paths to artifacts
    bg_path = "/Users/keshavlakhotia/.gemini/antigravity/brain/5b8a2db3-742e-4501-95eb-94ec21a83203/farm_background_1766113189876.png"
    bird_path = "/Users/keshavlakhotia/.gemini/antigravity/brain/5b8a2db3-742e-4501-95eb-94ec21a83203/test_bird_1766112292422.png" 
    
    generate_complex_video(bg_path=bg_path, bird_path=bird_path)
