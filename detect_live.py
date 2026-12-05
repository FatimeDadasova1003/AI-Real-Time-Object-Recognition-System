import time
import cv2
from ultralytics import YOLOE
names = [
    "person", "face", "hand", "mobile phone", "laptop", "keyboard", "computer mouse", "headphones", "earphones", "book", "notebook", "pen", "pencil", 
    "marker", "bottle", "cup", "backpack", "handbag", "chair", "table", "shoe", "wristwatch", "glasses", "helmet", "motorcycle helmet", "glove", "hat", 
    "screwdriver", "scissors", "remote control", "monitor", "cat", "dog"
]

model = YOLOE("yoloe-11s-seg.pt")
model.set_classes(names, model.get_text_pe(names))

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

fps = 0.0
while True:
    ok, frame = cap.read()
    if not ok:
        break

    start = time.time()
    results = model.predict(frame, conf = 0.25, imgsz = 640, verbose = False)
    annotated = results[0].plot(masks = False)

    current = 1.0 / (time.time() - start)
    fps= current if fps == 0 else 0.9 * fps + 0.1 * current

    cv2.putText(annotated, f"FPS: {fps:.1f}", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("Live detection (press q to quit)", annotated)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
cap.release()
cv2.destroyAllWindows()