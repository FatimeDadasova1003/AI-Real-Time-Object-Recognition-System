import threading
import time 
import cv2
from ultralytics import YOLOE
from tracker import Tracker

Names = [
     "person", "face", "hand", "mobile phone", "laptop", "keyboard", "computer mouse", "headphones", "earphones", "book", "notebook", "pen", "pencil", 
     "marker", "bottle", "cup", "backpack", "handbag", "chair", "table", "shoe", "wristwatch", "glasses", "helmet", "motorcycle helmet", "glove", "hat", 
     "screwdriver", "scissors", "remote control", "monitor", "cat", "dog"
]


FONT = cv2.FONT_HERSHEY_SIMPLEX

class Camera:

    def __init__(self, index = 0):
        self.cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        if not self.cap.isOpened():
            raise SystemExit("Could not opne webcam")
        self.frame = None
        self.counter = 0
        self.lock = threading.Lock()
        self.running = True 
        self.thread = threading.Thread(target = self._loop, daemon = True)
        self.thread.start()

    def _loop(self):
        while self.running:
            ok, frame = self.cap.read()
            if ok:
                with self.lock:
                    self.frame = frame
                    self.counter +=1

    def read(self):
        with self.lock:
            return None if self.frame is None else self.frame.copy()
        
    def stop(self):
        self.running = False
        self.thread.join()
        self.cap.release()

class Detector:

    def __init__(self, camera, weights, names, conf = 0.25, imgsz = 640):
        self.camera = camera
        self.conf = conf
        self.imgsz = imgsz
        self.model = YOLOE(weights)
        self.model.set_classes(names, self.model.get_text_pe(names))
        self.detections = []
        self.fps = 0.0
        self.version = 0
        self.pending_names = None
        self.lock = threading.Lock()
        self.running = True
        self.thread = threading.Thread( target = self._loop, daemon = True )
        self.thread.start()

    def set_vocabulary(self, names):
        with self.lock:
            self.pending_names = list(names)

    def _loop(self):
        while self.running:
            with self.lock:
                pending, self.pending_names = self.pending_names, None
            if pending:
                try:
                    self.model.set_classes(pending, self.model.get_text_pe(pending))
                except Exception as error:
                    print("Could not apply the new categories;", error)

            frame = self.camera.read()
            if frame is None:
                time.sleep(0.01)
                continue
            start = time.time()
            r = self.model.predict(frame, conf = self.conf, imgsz = self.imgsz, verbose = False)[0]
            dets = [(r.names[int(b.cls)], float(b.conf), tuple(int(v) for v in b.xyxy[0].tolist())) for b in r.boxes]
            speed = 1.0 / (time.time() - start)
            with self.lock:
                self.detections =dets
                self.version += 1
                self.fps = speed if self.fps == 0 else 0.8 * self.fps + 0.2 * speed
    def get(self):
        with self.lock:
            return list(self.detections), self.fps, self.version

    def stop(self):
        self.running = False
        self.thread.join()

def draw(frame, tracks, now):
    for t in tracks:
        x1, y1, x2, y2 = [int(v) for v in t.shown]
        fresh = now - t.last_seen < 0.8
        color = (0, 255, 0) if fresh else (0, 200, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        label = f"{t.name} {t.conf:.0%}"
        (w, h), _ = cv2.getTextSize(label, FONT, 0.7, 2)
        top = max(y1 - h -10, 0)
        cv2.rectangle(frame, (x1, top), (x1 + w + 8, top + h + 10), color, -1)
        cv2.putText(frame, label, (x1 + 4, top + h + 2), FONT, 0.7, (0, 0, 0), 2)
        

def main():
    camera = Camera()
    detector = Detector(camera, "yoloe-11m-seg.pt", Names)
    tracker = Tracker()

    shown, t0, view_fps = 0, time.time(), 0.0
    last_id, last_version = -1, 0
    while True:
        if camera.counter == last_id:
            time.sleep(0.005)
            cv2.waitKey(1)
            continue
        frame = camera.read()
        if frame is  None:
            continue
        last_id = camera.counter

        now = time.time()
        detections, det_fps, version = detector.get()
        if version != last_version:
            tracker.update(detections, now)
            last_version = version
        tracker.ease()
        tracks = tracker.visible(now)
        draw(frame, tracks, now)

        shown += 1
        if time.time() - t0 >=1.0:
            view_fps, shown, t0 = shown / (time.time() - t0), 0, time.time()
        cv2.putText(frame, f"Video: {view_fps:.0f} FPS | AI: {det_fps:.1f} FPS" f" | Objects: {len(tracks)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        cv2.imshow("Threaded detection (press q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    detector.stop()
    camera.stop()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
