# RedEyes

[العربية](README.ar.md)

> **Your data gives you away. Don't be like Wesker.**

A personal awareness project that turns ready-made computer vision tools into a short cinematic story: **one target hidden in an army of identical clones, exposed by a single detail, his red eyes.**





https://github.com/user-attachments/assets/5786810b-e669-40fc-9dac-cfe4d1f2f70c





## Why I made this

I have a real passion for video games, especially Resident Evil and its iconic characters, so I asked myself: **why not bring that passion into my studies and projects?**

RedEyes is the result. It also carries a simple awareness message: one small piece of data can be enough to single you out, even in a crowd.

## From start to finish

1. **The spark:** my love for games gave me the scene: Wesker, hidden in an army of identical clones, with only his red eyes to give him away.
2. **The foundation:** I used ready-made tools, `YOLO26n` for person detection, `ByteTrack` for tracking and `OSNet` for appearance-based re-identification, and tested them on real photos and faces. The test passed.
3. **The challenge in the story:** when everyone looks the same, appearance is not enough, so I added a simple `OpenCV` (HSV) check for the red eyes.
4. **The film:** synthetic scenes, a custom scanning HUD, radio voices generated locally with `Kokoro`, sound effects, and final editing in DaVinci Resolve.

```mermaid
flowchart LR
    A[Video] --> B[YOLO26n] --> C[ByteTrack] --> D[OSNet] --> E[Red-eye check] --> F[HUD: target identified]
```

## Run

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -U ultralytics opencv-python pillow numpy scipy soundfile pedalboard kokoro-onnx

python src\make_voice.py
python src\make_sfx.py
python src\main.py
```

## Notes and licenses

- A personal, educational and non-commercial awareness project.
- The scenes and music are AI-generated, as are the sound effects, except some taken from the free Mixkit library.
- The final video scenes are fully synthetic, and the repository contains no real surveillance footage or personal data.
- Resident Evil and its characters belong to Capcom. This is an unofficial fan project.
- Licenses: `Ultralytics YOLO` (AGPL-3.0), `Kokoro` weights (Apache 2.0), `kokoro-onnx` (MIT), UI sounds from Mixkit.

**Mansoor Alanazi** · [GitHub](https://github.com/MansoorAlanazi) · [Website](https://mansooralanazi.github.io/)
