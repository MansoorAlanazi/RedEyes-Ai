import time
import cv2
from ultralytics import YOLO

VIDEO_PATH = "data/videos/test.mp4"
OUTPUT_PATH = "outputs/track_preview.mp4"

# تحميل نموذج YOLO26n على كرت الشاشة
model = YOLO("yolo26n.pt")

cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    raise FileNotFoundError(f"تعذّر فتح الفيديو: {VIDEO_PATH}")

# قراءة خصائص الفيديو الأصلي لحفظ الناتج بنفس المقاس والسرعة
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
writer = cv2.VideoWriter(OUTPUT_PATH, fourcc, fps_in, (width, height))

unique_ids = set()
prev_time = time.perf_counter()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # كشف الأشخاص فقط (class 0) + تتبع ByteTrack مع الحفاظ على المعرفات بين الإطارات
    results = model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        classes=[0],
        device=0,
        verbose=False,
    )

    boxes = results[0].boxes
    if boxes is not None and boxes.id is not None:
        xyxy_list = boxes.xyxy.int().cpu().tolist()
        ids = boxes.id.int().cpu().tolist()
        confs = boxes.conf.cpu().tolist()

        for (x1, y1, x2, y2), track_id, conf in zip(xyxy_list, ids, confs):
            unique_ids.add(track_id)
            label = f"ID:{track_id} ({conf:.2f})"
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 0), 2)
            cv2.putText(
                frame,
                label,
                (x1, max(y1 - 8, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 220, 0),
                2,
            )

    # حساب FPS الفعلي
    now = time.perf_counter()
    fps = 1.0 / max(now - prev_time, 1e-6)
    prev_time = now

    cv2.putText(
        frame,
        f"FPS: {fps:.1f} | IDs: {len(unique_ids)}",
        (15, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 255, 255),
        2,
    )

    writer.write(frame)
    cv2.imshow("RedEyes - Step 1", frame)

    # اضغط q لإيقاف العرض مبكراً
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
writer.release()
cv2.destroyAllWindows()

print(f"Done! Output saved to: {OUTPUT_PATH}")
print(f"Total unique Tracking IDs seen: {len(unique_ids)}")