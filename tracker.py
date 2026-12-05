import time

def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2]- b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0

class Track:
    _next_id = 1

    def __init__(self, name, conf, box, now):
        self.id = Track._next_id
        Track._next_id += 1
        self.name = name
        self.conf = conf
        self.box = [float(v) for v in box]
        self.shown = list(self.box)
        self.hits = 1
        self.last_seen = now

    def update(self, conf, box, now, alpha):
        self.box = [alpha * n + (1 - alpha) * o for n, o in zip(box, self.box)]
        self.conf = alpha * conf + (1 - alpha) * self.conf
        self.hits += 1
        self.last_seen = now

class Tracker:
    def __init__(self, iou_threshold = 0.3, alpha = 0.5, min_hits = 2, max_age = 1.5):
        self.iou_threshold = iou_threshold
        self.alpha = alpha
        self.min_hits = min_hits
        self.max_age = max_age
        self.tracks = []

    def update(self, detections, now = None):
        now = now or time.time()
        pairs = []
        for ti, t in enumerate(self.tracks):
            for di, (name, conf, box) in enumerate(detections):
                if name == t.name:
                    score = iou(t.box, box)
                    if score >= self.iou_threshold:
                        pairs.append((score, ti, di))

        pairs.sort(reverse = True)
        used_tracks, used_dets = set(), set()
        for score, ti, di in pairs:
            if ti in used_tracks or di in used_dets:
                continue
            _, conf, box = detections[di]
            self.tracks[ti].update(conf, box, now, self.alpha)
            used_tracks.add(ti)
            used_dets.add(di)

        for di, (name, conf, box) in enumerate(detections):
            if di not in used_dets:
                self.tracks.append(Track(name, conf, box, now))

        self.tracks = [t for t in self.tracks if now - t.last_seen <= self.max_age]

    def ease(self, speed = 0.35):
        for t in self.tracks:
            t.shown = [s + speed * (b - s) for s, b in zip(t.shown, t.box)]

    def visible(self, now = None):
        now = now or time.time()
        return [t for t in self.tracks if t.hits >= self.min_hits and now - t.last_seen <= self.max_age]                       