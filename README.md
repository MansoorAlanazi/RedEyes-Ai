# RedEyes-Ai

[العربية](https://github.com/MansoorAlanazi/RedEyes-Ai/blob/main/README.ar.md)
> Your data gives you away. Don't be like Wesker.

A personal awareness project using ready-made computer vision tools to tell a short story: one target hiding in an army of identical clones, exposed by a single detail, his red eyes.



https://github.com/user-attachments/assets/601e18ec-f5a7-4e5f-876e-7ea5cbafb4df



## Why I built this

I like video games and visual storytelling, so I wanted to bring that interest into a technical project instead of showing plain bounding boxes on generic footage. RedEyes-Ai also carries a simple privacy reminder: one small detail in your data can be enough to pick you out in a crowd.

## From start to finish

1. **The idea:** Put one target among identical clones so only his glowing red eyes set him apart.
2. **The baseline:** Used ready-made tools (`YOLO26n` for detection, `ByteTrack` for tracking, and `OSNet` for appearance re-identification with SQLite) and tested them on real photos and faces first. The test worked.
3. **The twist:** When everyone looks the same, appearance matching falls short. I added a dual-range `OpenCV` (HSV) check for the glowing red eyes across four states: `UNKNOWN -> CANDIDATE -> CLONE -> DETECTED`.
4. **The visuals:** Tried multiple scene workflows (including Blender 5.x crowd tests and synthetic footage) before settling on five cohesive shots with no real surveillance video.
5. **The HUD:** Reworked the overlay several times so it stayed readable, removing circles over the eyes in favor of an open visor bracket, a live `FACES CHECKED` counter, and a frosted profile card.
6. **The audio:** Tested several `Kokoro v1.0` voice blends and removed destructive pitch shifting until landing on a gritty tactical blend (`am_onyx` and `am_michael`) with custom radio EQ, compression, mechanical clicks, and FM squelch static. Added a procedural stereo `BRAAM` (`src/make_sfx.py`), free Mixkit UI effects, and a calm dark underscore.
7. **The edit:** Put everything together in DaVinci Resolve with letterboxing, burned-in captions, and a closing card at `1080p @ 24fps`.

```mermaid
flowchart LR
    A[Video] --> B[YOLO26n] --> C[ByteTrack] --> D[OSNet] --> E[Red-eye HSV check] --> F[HUD: SUBJECT IDENTIFIED]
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

- Personal, educational, non-commercial awareness project.
- The scenes and music are AI-generated. Sound effects combine procedural Python audio and free Mixkit tracks.
- All final video footage is synthetic. This repository contains no real surveillance footage or personal data.
- Licenses: `Ultralytics YOLO` (AGPL-3.0), `Kokoro` weights (Apache 2.0), `kokoro-onnx` (MIT), UI sounds from Mixkit.

**Mansoor Alanazi** · [GitHub](https://www.google.com/search?q=https%3A%2F%2Fgithub.com%2FMansoorAlanazi) · [Website](https://www.google.com/search?q=https%3A%2F%2Fmansooralanazi.github.io%2F)
