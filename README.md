# Real Kamehameha 

![Real Kamehameha](assets/OIP.webp)

Throw a **Kamehameha** in real life. Real Kamehameha watches you through your webcam, tracks
your pose, and when you strike the classic cupped-hands stance it charges a glowing
energy ball — thrust your arms forward and it fires a full beam across the screen.


## How it works

It uses [MediaPipe](https://developers.google.com/mediapipe) pose landmarks to read
your shoulders, elbows, and wrists, then runs a tiny state machine:

| State | Trigger | Effect |
|-------|---------|--------|
| **IDLE** | hands apart / relaxed | nothing |
| **CHARGING** | wrists close together, arms bent | energy ball spins up between your hands |
| **FIRING** | wrists close, arms extended forward | kamehameha beam blasts outward |

Effects are alpha-blended onto the live camera feed and follow your dominant hand
with a bit of smoothing so the beam doesn't jitter.

## Requirements

- Python 3.x
- A webcam
- The `pose_landmarker_heavy.task` model (already included in this repo)

## Setup

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
python app.py
```

A window titled **dragon ball z** opens showing your camera. Get in frame, bring your
hands together to charge, then push forward to fire.

Press **`q`** or **`Esc`** to quit.

## Tips

- Stand back so your upper body and both arms are visible.
- Good, even lighting helps the pose tracker lock on.
- Detection thresholds (wrist distance, arm angle) live near the top of `main()` in
  [app.py](app.py) — tweak them if charging/firing triggers too easily or not enough.



---

The code is a bit rough, but go ahead and mess with it.
