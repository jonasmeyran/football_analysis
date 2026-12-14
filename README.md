# Football Analysis

## Overview

Football Analysis is a computer vision project designed to automatically analyze football matches from video footage using YOLO, object tracking and machine learning techniques.

The project identifies and tracks players, assigns them to their respective teams, corrects tracking inconsistencies and estimates ball possession throughout the match.

## Features

- Player and ball detection using a trained YOLO model.
- Object tracking across video frames.
- Ball position interpolation to handle missing detections.
- Automatic team assignment based on jersey colors.
- Player tracking ID correction.
- Team assignment correction.
- Player ball possession detection.
- Team ball possession statistics.
- Annotated video generation.
- Execution time monitoring for each processing stage.

## Technologies

- Python
- YOLO
- Ultralytics
- OpenCV
- NumPy
- Machine Learning
- Computer Vision
- Git LFS

## Installation

### Prerequisites

Make sure the following tools are installed:

- Python
- Git
- Git LFS

### 1. Clone the repository

```bash
git lfs install
git clone https://github.com/jonasmeyran/football_analysis.git
cd football_analysis
git lfs pull
```

Git LFS is used to store the trained YOLO model due to its file size.

### 2. Create a virtual environment (recommended)

```bash
python -m venv .venv
```

Activate the virtual environment on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

On Linux or macOS:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

## Usage

Run the following command from the project root directory:

```bash
python main.py
```

The trained YOLO model and a sample football video are provided in the repository.

No additional model training is required to run the default analysis.

**Input video:**

```
input_videos/08fd33_4.mp4
```

**Trained model:**

```
models/best.pt
```

**Generated output:**

```
output_videos/output_video.avi
```

The `output_videos/` and `stubs/` directories are automatically created during execution.

Processing time may vary depending on the video length and available hardware.

## Processing Pipeline

The video analysis is performed through the following stages:

1. Video loading.
2. Object detection and tracking.
3. Ball position interpolation.
4. Player team assignment.
5. Player tracking and team assignment correction.
6. Team color assignment.
7. Ball possession estimation.
8. Video annotation.
9. Output video generation.

## Project Structure

```
football_analysis/
├── development_and_analysis/
├── input_videos/
│   └── 08fd33_4.mp4
├── models/
│   └── best.pt
├── player_ball_assigner/
├── team_assigner/
├── trackers/
├── utils/
├── output_videos/
├── stubs/
├── .gitattributes
├── .gitignore
├── main.py
├── requirements.txt
└── README.md
```

| Directory | Description |
|---|---|
| `development_and_analysis/` | Development and analysis experiments |
| `input_videos/` | Input football videos |
| `models/` | Trained YOLO model |
| `player_ball_assigner/` | Ball possession assignment |
| `team_assigner/` | Player team identification |
| `trackers/` | Object tracking and tracking correction |
| `utils/` | Utility functions |
| `output_videos/` | Generated annotated videos |
| `stubs/` | Cached tracking data |

## Custom Video Analysis

To analyze another football video, place it inside the `input_videos/` directory and update the video path in `main.py`:

```python
video_frames = read_video('input_videos/your_video.mp4')
```

The detection model can also be replaced by modifying the model path:

```python
tracker = Tracker('models/your_model.pt')
```

## Future Improvements

- Player speed and distance estimation.
- Camera movement compensation.
- Pitch perspective transformation.
- Player heatmaps.
- Pass detection and analysis.
- Advanced team and individual player statistics.
- Processing performance optimization.

## Author

**Jonas Meyran**

GitHub: https://github.com/jonasmeyran