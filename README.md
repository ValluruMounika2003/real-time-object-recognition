# Real-Time Object Recognition System

This project is a real-time object recognition system built using Python, OpenCV, and YOLOv8. It uses a webcam to detect and identify different objects such as people, mobile phones, laptops, bottles, chairs, and other everyday items.

The system captures live video from the webcam, processes each frame using the YOLOv8 model, and displays the detected objects with bounding boxes and confidence scores.

## Features

* Real-time object detection through webcam
* Detects multiple objects simultaneously
* Displays object names and confidence scores
* Uses YOLOv8 for accurate detection
* Simple and easy-to-use interface

## Technologies Used

* Python
* OpenCV
* YOLOv8 (Ultralytics)

## How to Run

1. Install the required libraries:

```bash
pip install ultralytics opencv-python
```

2. Make sure the `yolov8n.pt` model file is in the project folder.

3. Run the program:

```bash
python weapon_detector.py
```

4. Press **Q** to close the application.

## Project Goal

The main goal of this project is to understand the basics of computer vision and object detection using modern AI models. It demonstrates how YOLOv8 can be used to recognize and classify objects in real time from a webcam feed.

## Author

Valluru Mounika

