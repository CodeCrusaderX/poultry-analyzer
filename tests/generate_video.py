import cv2
import numpy as np
import os

def generate_synthetic_video(output_path="test_video.mp4", duration=2, fps=30, image_path="bird.png"):
    width, height = 640, 480
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    frames = duration * fps
    
    # Load and resize bird image
    bird_img = cv2.imread(image_path)
    if bird_img is None:
        raise ValueError(f"Could not load image {image_path}")
    
    # Resize to simpler size
    target_w, target_h = 100, 100
    bird_img = cv2.resize(bird_img, (target_w, target_h))
    
    start_x, start_y = 100, 100
    end_x, end_y = 500, 400
    
    for i in range(frames):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        
        # Interpolate position
        alpha = i / frames
        x = int(start_x * (1 - alpha) + end_x * alpha)
        y = int(start_y * (1 - alpha) + end_y * alpha)
        
        # Overlay bird
        # Ensure bounds
        if x + target_w <= width and y + target_h <= height:
            frame[y:y+target_h, x:x+target_w] = bird_img
        
        out.write(frame)
        
    out.release()
    print(f"Generated {output_path}")

if __name__ == "__main__":
    # Use the absolute path to the generated image
    # Note: Replace this with the actual path from the previous step
    img_path = "/Users/keshavlakhotia/.gemini/antigravity/brain/5b8a2db3-742e-4501-95eb-94ec21a83203/test_bird_1766112292422.png" 
    generate_synthetic_video(image_path=img_path)
