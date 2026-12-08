# Disability Fitness Training

A Streamlit exercise tracker for adapted workouts. It uses a webcam and
MediaPipe Pose to estimate movement progress and count repetitions. The app
also includes reference videos and a simple progress dashboard.

## Features

- **Shoulder External Rotation**
- **Adapted Burpees**
- **Seated Wood Chop**
- **In & Out Both Arms**
- **Side Reach (Both Arms)**
- Live webcam view with pose landmarks and movement/repetition feedback
- Reference videos for each exercise
- Session history and total repetitions by exercise in a CSV dashboard

## Requirements

- Windows, macOS, or Linux
- Python installed and available as `python` on your command line
- A webcam for live tracking
- Permission for your browser and operating system to access the webcam

The dependencies are listed in [`req.txt`](req.txt). The application uses
Streamlit, OpenCV, MediaPipe, NumPy, pandas, and Matplotlib.

## Run the app

Open a terminal and change to this directory:

```powershell
cd C:\Users\dewan\Coding\sspu\SSPU_hackathon-1\exercises\Disablity_Fitness_training
```

Create and activate a virtual environment (recommended):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell prevents activation, you can invoke the environment's Python
directly instead:

```powershell
.\.venv\Scripts\python.exe -m pip install -r req.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Otherwise, install dependencies and start Streamlit:

```powershell
python -m pip install -r req.txt
python -m streamlit run app.py
```

Streamlit will print a local URL (usually `http://localhost:8501`). Open it in
your browser. Keep the terminal running while you use the app; press **Ctrl+C**
in that terminal to stop the server.

> Run the command from this folder. The app uses relative paths for its
> `videos` directory and `exercise_log.csv`.

## Using the tracker

1. Open the **Exercise Tracker** tab and choose an exercise.
2. Allow webcam access when prompted.
3. Select **Start Camera** to begin tracking. Position yourself so your body
   and the movement being tracked are visible in the camera frame.
4. The app displays the camera feed and, when available, the exercise's
   reference video.
5. To end a session, turn off **Start Camera** or stop the Streamlit server
   with **Ctrl+C** in the terminal.
6. Open **Progress Dashboard** to view recorded sessions and repetition totals.
   The **Reference Videos** tab can be used to view the exercise clips.

Each completed session is appended to `exercise_log.csv` with its date, time,
exercise name, and repetition count. The CSV is created on the first logged
session if it does not already exist. Keep or back up this file if you want to
preserve your history.

## Project layout

```text
Disablity_Fitness_training/
├── app.py                  # Streamlit interface and dashboard
├── req.txt                 # Python dependencies
├── exercise_log.csv        # Session history (created if needed)
├── modules/                # Individual exercise trackers
└── videos/                 # Exercise reference clips
```

## Troubleshooting

- **Camera unavailable:** Close other apps that may be using the camera, check
  OS/browser camera permissions, and reload the Streamlit page.
- **Reference video missing:** Check that the corresponding MP4 is present in
  `videos/` and that the app was started from this directory.
- **Dependency installation fails:** Check that Python and pip are installed,
  then try upgrading pip with `python -m pip install --upgrade pip` before
  installing `req.txt` again.

## Safety note

This project is a basic exercise-tracking aid, not medical advice or a
substitute for a qualified professional's guidance. Exercise suitability and
movement-tracking accuracy can vary by person and setup. Choose movements
appropriate for you, use a safe environment, and stop if you feel pain or
unwell.
