# AI Real-Time Voice Studio & Translator

A professional Voice Conversion and Speech-to-Speech Translation system built with FastAPI and RVC.

## Features

- **Voice Conversion:** Clone voices using RVC logic.
- **Multilingual Translation:** Real-time German to Nepali (and other languages) translation.
- **AI Effects:** Robot and Monster voice effects.
- **GPU Optimized:** Designed for NVIDIA RTX 3060 using CUDA.

## Tech Stack

- **Backend:** FastAPI
- **AI Engines:** RVC, Faster-Whisper, Edge-TTS
- **Audio Processing:** Librosa, Parselmouth (Praat), Soundfile

## Installation

1. Clone the repo
2. Create venv: `python -m venv venv`
3. Install dependencies: `pip install -r requirements.txt`
4. Install FFmpeg on your system.
5. Add RVC models (.pth) to the `weights/` folder.
6. Run: `python main.py`
