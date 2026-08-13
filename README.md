# UBFC-rPPG Remote Heart Rate Estimation

This project implements a remote photoplethysmography (rPPG) heart-rate estimation pipeline for the UBFC-rPPG dataset. The application reads video frames, extracts facial color changes caused by blood circulation, and estimates heart rate from the resulting pulse signal.

## Project overview

- Remote heart rate estimation from RGB video data
- Face ROI tracking and signal extraction from video frames
- rPPG signal processing using CHROM / POS-inspired methods
- FFT-based heart rate estimation in the physiological range
- Optional Eulerian Video Magnification (EVM) preview for visualizing pulse-induced color changes
- Graphical user interface for selecting input videos and viewing results

## Main files

- `rPPG.py`: main application and processing pipeline

## Dataset information

The project is based on the UBFC-rPPG dataset.
More information: https://sites.google.com/view/ybenezeth/ubfcrppg

**Important note for Dataset 2:**
For subjects 21 and 27, facial images must not be included in any publication, presentation, or report.

## Ground truth format

The UBFC-rPPG dataset provides ground-truth pulse-oximeter data in two formats.

**Dataset 1: `gtdump.xmp`**
- Column 1: Timestep (ms)
- Column 2: Heart rate (HR)
- Column 3: SpO2
- Column 4: PPG signal

**Dataset 2: `ground_truth.txt`**
- Line 1: PPG signal
- Line 2: Heart rate (HR)
- Line 3: Timestep (seconds, scientific notation)

## Evaluation note

The sensor-provided heart rate values were not used directly for evaluation. Instead, the method compares the heart rate estimated from the remote PPG signal against the heart rate estimated from the contact PPG signal, which serves as the reference signal.

## Requirements

Python 3.10+

Install dependencies with:

```bash
pip install opencv-python numpy scipy matplotlib Pillow
```

## Usage

Run the application from the project directory:

```bash
python rPPG.py
```

Then select a UBFC-rPPG video and the corresponding ground-truth file to process the signal and estimate heart rate.

## Repository purpose

This project is intended for research and experimentation with remote PPG signal extraction and heart-rate estimation from webcam or video-based face recordings.
