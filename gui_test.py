import sys 
from PySide6.QtWidgets import QApplication, QWidget, QVBoxLayout, QLabel, QPushButton

app = QApplication(sys.argv)

window = QWidget()
window.setWindowTitle("PySide6 test")
layout = QVBoxLayout(window)
label = QLabel("Hello! Press the button")
button = QPushButton(label)
layout.addWidget(label)
layout.addWidget(button)

count = 0

def on_click():
    global count
    count +=1
    label.setText(f"Clicked {count} times")

button.clicked.connect(on_click)

window.resize(300, 120)
window.show()
sys.exit(app.exec())