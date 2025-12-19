import requests
import os

def test_live_api():
    base_url = "http://localhost:8001"
    
    # 2. Check Health
    print("Checking health...")
    try:
        resp = requests.get(f"{base_url}/health")
        if resp.status_code != 200:
            print(f"Health check failed: {resp.text}")
            return
        print("Health check OK.")
    except Exception as e:
        print(f"Could not connect to server: {e}")
        return

    # 3. Analyze Video
    print("Analyzing video...")
    files = {'file': open('test_video.mp4', 'rb')}
    resp = requests.post(f"{base_url}/analyze_video", files=files, data={'conf_thresh': 0.01})
    
    if resp.status_code == 200:
        data = resp.json()
        print("Analysis successful!")
        print(f"Counts: {len(data['counts'])} frames processed")
        print(f"Tracks Sample: {data['tracks_sample'].keys()}")
        print(f"Weight Estimates: {data['weight_estimates']}")
        
        if len(data['weight_estimates']) > 0:
            print("PASSED: Weight estimates found.")
        else:
            print("WARNING: No weight estimates found (Check detection threshold?)")
    else:
        print(f"Analysis failed: {resp.status_code} - {resp.text}")

if __name__ == "__main__":
    test_live_api()
