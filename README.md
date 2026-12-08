# Normal Fitness Training

The standard exercise trackers provide webcam-based repetition counting for
bicep curls, squats, and pushups. They use MediaPipe Pose to estimate body
landmarks, calculate joint angles, and display movement feedback over the
camera feed.

## Exercises

- **Bicep Curl** — tracks both arms and counts a repetition after the arms curl
  and return.
- **Squat** — tracks the left hip, knee, and ankle to estimate squat depth and
  count repetitions.
- **Pushup** — tracks the left shoulder, elbow, and wrist to estimate pushup
  depth and count repetitions.

## Requirements

- Windows, macOS, or Linux
- Python installed and available as `python` on your command line
- A webcam, with permission for the operating system and browser to access it
- The project dependencies listed in the repository's `requirements.txt`

## Run the app

Open a terminal at the project root:

```powershell
cd C:\Users\dewan\Coding\sspu\SSPU_hackathon-1
```

Create and activate a virtual environment (recommended):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the dependencies and start the Flask server:

```powershell
python -m pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:5000` in your browser and choose an exercise. The live
camera feed and repetition feedback appear on the exercise page. Keep the
terminal open while using the app; press **Ctrl+C** there to stop the server.

> Start the app from the project root. The Flask app imports the exercise
> trackers from there and uses the root-level templates.

## How tracking works

The app processes webcam frames with the selected exercise tracker. Keep the
relevant body landmarks visible and position yourself so the camera can see
the movement clearly. The overlay displays the estimated depth or curl
progress, form feedback, and the repetition count for the current process.

The `/dashboard` page is available at `http://127.0.0.1:5000/dashboard`. It
expects an `exercise_log.csv` file in the project root to display the
repetition chart. The current standard exercise trackers do not write session
data to that file.

## Project layout

```text
SSPU_hackathon-1/
├── app.py                         # Flask app and webcam streaming routes
├── requirements.txt               # Project Python dependencies
├── core/
│   └── utils.py                   # Shared joint-angle and logging helpers
├── exercises/
│   ├── bicep/bicep_tracker.py     # Bicep curl frame processing
│   ├── pushup/pushup_tracker.py   # Pushup frame processing
│   └── squat/squat_tracker.py     # Squat frame processing
└── templates/                     # Exercise selection and tracking pages
```

## Troubleshooting

- **Camera unavailable:** Close other apps using the camera, check camera
  permissions, and reload the page.
- **No landmarks or inaccurate counts:** Improve lighting, keep the tracked
  joints visible, and position the camera to show the movement from the side
  where the tracker looks for landmarks.
- **Import or dependency errors:** Run the install command from the project
  root and verify that the intended Python environment is active.

## Safety note

This project is a basic exercise-tracking aid, not medical advice or a
substitute for a qualified professional's guidance. Tracking accuracy and
exercise suitability can vary. Choose movements appropriate for you, use a
safe environment, and stop if you feel pain or unwell.
