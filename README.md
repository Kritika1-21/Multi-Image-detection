# Multi-Object Detection and Tracking in Sports Video

## Overview

This project detects and tracks multiple players in a sports video using YOLOv8 and Deep SORT. Each player is assigned a unique ID that persists across frames.

## Features

* Real-time object detection (players)
* Multi-object tracking with unique IDs
* Annotated output video

## Tech Stack



* Python
* OpenCV
* YOLOv8
* Deep SORT

## How to Run

1. Install dependencies:
   pip install ultralytics opencv-python numpy deep-sort-realtime

2. Place video as:
   input_video.mp4

3. Run:
   python main.py

## Output

* output.mp4 with bounding boxes and IDs

## Model Used

YOLOv8 (Ultralytics)

## Tracker Used

Deep SORT

## Challenges

* Occlusion between players
* Similar appearance
* Motion blur

## Limitations

* ID switching in crowded scenes
* Performance depends on video quality

## Future Improvements

* Use YOLOv8m for better accuracy
* Add trajectory visualization
* Improve re-identification
  Links:
  

  Video lInk : https://drive.google.com/file/d/1_T9vtUDfqugS2SdrcH3YuZJmBs9uIS_S/view?usp=sharing
Deployment Link :https://multi-image-detection.streamlit.app/

