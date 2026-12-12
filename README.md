Name - Bhargavi Newale

# Object-detection-and-distance-estimation
YOLOv11-based object detection, monocular distance estimation, and edge optimization using FP16 and INT8 quantization for robotics navigation.

#Project Overview

This project focuses on object detection and distance estimation for robotics navigation. It uses a custom-trained Ultralytics YOLO model to detect road-related objects and estimates their distance from a camera using monocular geometry.
This project also explores about the model optimization through FP16 inference and INT8 quantization using OpenVINO for edge deployment.

#Objectives
1. Detect objects relevant to road navigation and also, estimates approximate object distances using camera geometry.
2. Evaluate model performance on CPU and GPU and explores FP16 and INT8 model optimization.
3. Compare detection accuracy before and after INT8 quantization.

#Object Classes
The model detects four classes:
1. Traffic Cone
2. Guard Rail
3. Road Barrier
4. Stop Sign

#Dataset
A custom combined dataset was used for training and validation.
Validation images: 668
Object classes: 4
Validation instances: 4,379

#Distance Estimation
Distance is estimated using the monocular camera geometry formula:
D = (f * W) / P

Where:
D = Estimated distance
f = Camera focal length in pixels
W = Assumed real-world object width
P = Detected object width in pixels

The implementation uses an assumed focal length of 700 pixels and approximate real-world object widths. These estimates are not calibrated ground-truth measurements.

#Repository Structure

Object-detection-and-distance-estimation/
│
├── README.md
├── requirements.txt
├── data.yaml
├── src/
├── models/
├── results/
├── docs/
└── outputs/

Contact:
Mobile No. - 9699927484
Email - bhargavinewale@gmail.com
