import time
import cv2
from ultralytics import YOLOE

model = YOLOE("yoloe-11s-seg-pf.pt")
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
for _ in range(10):
    ok, frame = cap.read()
cap.release()
if not ok:
    raise SystemExit("Could not read from webcam")

start = time.time()
results = model.predict(frame, conf = 0.25, verbose = False)
elapsed = time.time() - start
print(f"Inference time: {elapsed:.2f} s")
result = results[0]
for box in result.boxes:
    name = result.names[int(box.cls)]
    print(f"{name}: {float(box.conf):.0%}")

cv2.imshow("Detections (press any key)", result.plot())
cv2.waitKey(0)
cv2.destroyAllWindows()