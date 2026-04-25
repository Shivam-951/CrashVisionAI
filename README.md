# 🚗 CrashVisionAI

![Python](https://img.shields.io/badge/Python-3.10-blue)
![Flask](https://img.shields.io/badge/Flask-WebApp-black)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Detection-red)

CrashVisionAI is a computer vision web application that analyzes traffic footage and detects vehicle collisions using YOLOv8 object detection, tracking, and custom motion heuristics.

## Demo Screenshots
 
### Loading Screen
![Loading](screenshots/screenshot_1_loading.png)

### Live Detection (OpenCV Window)
![Detection](screenshots/screenshot_2_detection.png)

### Multiple Crash Detection
![CV Window](screenshots/screenshot_3_cv_window.png)

### Web Results Dashboard
![Web Results](screenshots/screenshot_4_web_results.png)

### Safe Video Result
![Safe](screenshots/screenshot_5_safe_result.png)

## Tech Stack
- YOLOv8s (Object Detection)
- BotSort (Multi-Object Tracking)
- OpenCV (Video Processing)
- Flask (Web Application)
- Python 3.10

## How It Works
1. YOLOv8 detects and tracks all vehicles frame by frame
2. BotSort assigns unique IDs to each vehicle
3. Custom collision logic checks IoU overlap, speed, and direction
4. Same-direction filter removes false positives
5. Motion filter skips static frames for speed

## Setup
```bash
git clone https://github.com/Shivam-951/CrashVisionAI
cd CrashVisionAI
python -m venv venv
venv\Scripts\activate
pip install ultralytics opencv-python flask
python -c "from ultralytics import YOLO; YOLO('yolov8s.pt')"
move yolov8s.pt models\yolov8s.pt
python app.py
```

## Results
| Metric | Value |
|---|---|
| Model | YOLOv8s |
| Processing Speed | ~3x realtime with frame skip |
| Severity Levels | LOW / MEDIUM / HIGH |
| Multiple Crash Detection | Yes |
| Motion Filter | Yes |


## Future Improvements

- Real-time CCTV integration
- Emergency alert system
- Cloud dashboard
- Better deep learning crash classification

## Project Structure

CrashVisionAI/
├── app.py
├── detect.py
├── models/
├── templates/
├── static/
└── uploads/

## Author
Shivam | Computer Vision Portfolio Project