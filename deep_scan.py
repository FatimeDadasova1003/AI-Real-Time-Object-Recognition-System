import cv2
import torch
import torchvision
from PIL import Image
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (QDialog, QHBoxLayout, QVBoxLayout, QLabel, QListWidget)

model_name = "google/owlv2-base-patch16-ensemble"
THRESHOLD = 0.20

_processor = None
_model = None

def _load():
    global _processor, _model
    if _model is None:
        from transformers import Owlv2Processor, Owlv2ForObjectDetection
        _processor = Owlv2Processor.from_pretrained(model_name)
        _model = Owlv2ForObjectDetection.from_pretrained(model_name).eval()

def run_owl(frame_bgr, names, threshold = THRESHOLD):
    _load()
    image = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    queries = [f"a photo of a {n}" for n in names]
    inputs = _processor(text = [queries], images = image, return_tensors = "pt")
    with torch.no_grad():
        outputs = _model(**inputs)

    scores = torch.sigmoid(outputs.logits[0])
    best_score, best_query = scores.max(dim = 1)
    keep = best_score > threshold    
    cx, cy, w, h = outputs.pred_boxes[0][keep].unbind(-1)
    size = max(image.size)
    xyxy = torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], -1) * size
    sc, lab = best_score[keep], best_query[keep]
    kept = torchvision.ops.batched_nms(xyxy, sc, lab, 0.3)

    results = []
    for i in kept:
        box = tuple(int(v) for v in xyxy[i].tolist())
        results.append((names[int(lab[i])], float(sc[i]), box))
    results.sort(key = lambda r:  -r[1])
    return results

class ScanWorker(QThread):
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, frame, names, parent = None):
        super().__init__(parent)
        self.frame = frame
        self.names = names

    def run(self):
        try:
            self.done.emit(run_owl(self.frame, self.names))
        except Exception as error:
            self.failed.emit(str(error))

class DeepScanDialog(QDialog):
    def __init__(self, frame, results, parent = None):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle("Deep Scan results")
        self.resize(1100, 560)

        canvas = frame.copy()
        for name, score, (x1, y1, x2, y2) in results:
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f"{name} {score:.0%}"
            cv2.putText(canvas, label, (x1 + 4, max(y1 + 22, 22)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        image = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(image).scaledToWidth(760, Qt.TransformationMode.SmoothTransformation)

        picture = QLabel()
        picture.setPixmap(pixmap)
        picture.setAlignment(Qt.AlignmentFlag.AlignTop)

        info = QLabel(f"{len(results)} objects found")
        info.setStyleSheet("font-size: 20px; font-weight: bold;")
        found = QListWidget()
        found.addItems([f"{name}   {score:.0%}" for name, score, _ in results])

        side = QVBoxLayout()
        side.addWidget(info)
        side.addWidget(found, 1)
        side_widget = QLabel()
        side_widget.setLayout(side)
        side_widget.setFixedWidth(280)

        layout = QHBoxLayout(self)
        layout.addWidget(picture, 1)
        layout.addWidget(side_widget)

