# Fingerprint-Based Attendance System

This is a Python-based attendance system that uses fingerprint image matching.

## Technologies Used
- Python
- OpenCV
- NumPy
- SIFT
- FLANN

## Project Description
This project was developed as a school project. The system compares fingerprint images and tries to match them with stored fingerprint templates.

The project includes two main Python files:
- `setup_and_train.py`: prepares the fingerprint data and creates feature templates.
- `attendance.py`: checks a selected fingerprint image and marks attendance based on the matching result.

## Main Features
- Fingerprint image reading
- Feature extraction using SIFT
- Fingerprint matching using FLANN
- Simple attendance checking logic
- Manual fingerprint image selection

## Note
The fingerprint image dataset and trained template files are not included in this repository.