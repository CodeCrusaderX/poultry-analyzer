# Poultry Video Analysis Prototype

This application analyzes CCTV footage of poultry farms to detect birds, count them, and estimate a relative weight index using computer vision (YOLOv11).

## Features
- **Bird Counting**: Detects and counts birds over time.
- **Weight Estimation**: Uses pixel area as a proxy for weight.
- **Annotated Video**: Outputs video with bounding boxes and tracking IDs.
- **REST API**: Simple FastAPI interface for integration.

## Prerequisites
- Python 3.9+
- [Git](https://git-scm.com/downloads)

## Installation Guide (For Friends)

1.  **Clone the Repository**
    Open your terminal or command prompt and run:
    ```bash
    git clone <YOUR_GITHUB_REPO_URL>
    cd HuzailTask
    ```

2.  **Set up a Virtual Environment (Recommended)**
    ```bash
    # Windows
    python -m venv venv
    venv\Scripts\activate

    # Mac/Linux
    python3 -m venv venv
    source venv/bin/activate
    ```

3.  **Install Dependencies**
    ```bash
    pip install -r requirements.txt
    ```

## Usage

1.  **Start the Server**
    ```bash
    uvicorn main:app --port 8000
    ```

2.  **Open the Application**
    Open your web browser and go to:
    **[http://127.0.0.1:8000](http://127.0.0.1:8000)**

3.  **Analyze a Video**
    - Click on `POST /analyze_video` -> **Try it out**.
    - Upload an MP4 video file.
    - Click **Execute**.
    - Wait for the processing to finish. You will see the counts and weight estimates in the response.

## Troubleshooting
- **Missing `cv2` error**: Run `pip install opencv-python-headless`.
- **Numpy errors**: This project requires `numpy<2`. The requirements file handles this, but if you have issues, run `pip install "numpy<2"`.
