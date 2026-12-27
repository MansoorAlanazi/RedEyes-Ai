"""False-positive check: run the decision rule on footage that does not show the
target. Nothing should be confirmed.

    python src\\test_no_target.py                      # scenes before the target (first 18 s)
    python src\\test_no_target.py other.mp4 9999       # a whole video without the target
"""
import sys

import cv2

from main import (VIDEO_PATH, FaceTracker, TargetLock, eyes_in_face, find_faces,
                  find_red_eyes, load_face_net)

path = sys.argv[1] if len(sys.argv) > 1 else VIDEO_PATH
until = float(sys.argv[2]) if len(sys.argv) > 2 else 18.0

cap = cv2.VideoCapture(path)
if not cap.isOpened():
    raise FileNotFoundError(f"Could not open video: {path}")
fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
net, lock = load_face_net(), TargetLock()
frames = pairs = checks = confirmed = 0

while frames / fps < until:
    ok, frame = cap.read()
    if not ok:
        break
    frames += 1
    eyes = eyes_in_face(frame, lock.box) if lock.locked else find_red_eyes(frame)
    pairs += eyes is not None
    was_locked, was_confirmed = lock.locked, lock.confirmed
    lock.update(eyes, find_faces(net, frame))
    checks += lock.locked and not was_locked
    if lock.confirmed and not was_confirmed:
        confirmed += 1
        print(f"FALSE MATCH at {frames / fps:.2f}s")

print(f"Frames tested: {frames}")
print(f"Frames with a red pair: {pairs}")
print(f"Eye checks started: {checks}")
print(f"False matches: {confirmed}")
print("PASS" if confirmed == 0 else "FAIL")
