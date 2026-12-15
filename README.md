# Car Colour Detection and Vehicle Counting

## Overview
A computer vision project that detects vehicles and people in traffic images using YOLO11n. It identifies vehicle colours and provides object counts through a Streamlit interface.

## Features
- Vehicle detection using YOLO11n.
- Detection and counting of cars and people.
- Blue car identification using HSV colour analysis.
- Bounding-box visualisation.
- Image upload and preview.
- Interactive Streamlit interface.

## Technologies Used
- Python
- YOLO11n (Ultralytics)
- OpenCV
- Streamlit
- NumPy
- Pillow

## Project Structure
Car-Colour-Detection/
- app.py
- detection.py
- requirements.txt
- .gitignore

## Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Car-Colour-Detection
```

Install dependencies:

```bash
pip install -r requirements.txt
```

The YOLO11n model file (`yolo11n.pt`) must be available in the project directory. If it is not included, Ultralytics may download it when the application runs.

## Run the Application

```bash
python -m streamlit run app.py
```

## Current Status
Initial working prototype. Detection and counting have been tested on sample traffic images.

## Limitations
- Detection accuracy depends on image quality and visibility.
- Colour classification can be affected by lighting and shadows.
- The prototype has not been validated for real-world traffic management.

## Future Improvements
- Improve colour classification under varying lighting.
- Test on larger and more diverse traffic datasets.
- Extend support for video-based traffic analysis.
- Improve detection accuracy and performance.

## Author
Developed as a computer vision project using Python and YOLO11n.
