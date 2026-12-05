import time 
import cv2
from ultralytics import YOLOE

model = YOLOE("yoloe-11s-seg.pt")
names = [
    "person", "face", "hand", "mobile phone", "laptop", "keyboard", "computer mouse", "headphones", "earphones", "book", "notebook", "pen", "pencil", 
    "marker", "bottle", "cup", "backpack", "handbag", "chair", "table", "shoe", "wristwatch", "glasses", "helmet", "motorcycle helmet", "glove", "hat", 
    "screwdriver", "scissors", "remote control", "monitor", "cat", "dog"
]
model.set_classes(names, model.get_text_pe(names))

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
for _ in range(10):
    ok, frame = cap.read()
cap.release()
if not ok:
    raise SystemExit("Could not read from webcam")

model.predict(frame, conf = 0.25, verbose = False)
start = time.time()
results = model.predict(frame, conf = 0.25 , verbose = False)
print(f"Inference time: {time.time() - start:.2f} s")

result = results[0]
for box in result.boxes:
    print(f"{result.names[int(box.cls)]}: {float(box.conf):.0%}")

cv2.imshow("Detections (press any key)", result.plot(masks = False))
cv2.waitKey(0)
cv2.destroyAllWindows