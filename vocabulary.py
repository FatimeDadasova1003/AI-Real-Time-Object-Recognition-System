import json
import os 
from PySide6.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QLabel, QListWidget, QLineEdit, QPushButton)
from detect_threaded import Names as DEFAULT_NAMES

class Vocabulary:
    def __init__(self, path = "vocabulary.json"):
        self.path = path
        self.names = list(DEFAULT_NAMES)
        if os.path.exists(path):
            try:
                with open(path, encoding = "utf-8") as f:
                    data = json.load(f)
                if isinstance(data, list) and data:
                    self.names = [str(n) for n in data]
            except (OSError, json.JSONDecodeError):
                pass

    def save(self):
        with open(self.path, "w", encoding = "utf-8") as f:
            json.dump(self.names, f, indent = 2)

    def add(self, name):
        name = " ".join(name.split()).lower()
        if not name:
            return False, "Type a name first"
        if len(name) > 40:
            return False, "That name is too long"
        if name in self.names:
            return False, f"'{name}' is already is the list" 
        self.names.append(name)
        self.save()
        return True, f"Added '{name}'"

    def remove(self, names):
        remaining = [n for n in self.names if n not in names]
        if not remaining:
            return False, "Keep at least one category"
        self.names = remaining
        self.save()
        return True, f"Removed {len(names)} categor{'y' if len(names) == 1 else 'ies'}"

    def reset(self):
        self.names = list(DEFAULT_NAMES)
        self.save()

class VocabularyDialog(QDialog):

    def __init__(self, vocab, on_change, parent = None):
        super().__init__(parent)
        self.vocab = vocab
        self.on_change = on_change 
        self.setWindowTitle("Object categories")
        self.resize(360, 540)
        self.setStyleSheet(""" 
                    QLineEdit { background-color: #516e96; border: 1px solid #3a3a44; border-radius: 6px; padding: 6px; }
                    QListWidget {background-color: #4a4a57; border: none; border-radius: 6px; padding: 4px; }""") 
        self.info = QLabel()
        self.list = QListWidget()
        self.list.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        self.input = QLineEdit()
        self.input.setPlaceholderText("New category, e.g. stapler")
        self.add_btn = QPushButton("Add")
        self.remove_btn = QPushButton("Remove selected")
        self.reset_btn = QPushButton("Reset to default list")
        self.message = QLabel("")

        add_row = QHBoxLayout()
        add_row.addWidget(self.input, 1)
        add_row.addWidget(self.add_btn)

        layout = QVBoxLayout(self)
        layout.addWidget(self.info)
        layout.addWidget(self.list, 1)
        layout.addLayout(add_row)
        layout.addWidget(self.remove_btn)
        layout.addWidget(self.reset_btn)
        layout.addWidget(self.message)

        self.add_btn.clicked.connect(self.add)
        self.input.returnPressed.connect(self.add)
        self.remove_btn.clicked.connect(self.remove)
        self.reset_btn.clicked.connect(self.reset)

    def showEvent(self, event):
        self.refresh()
        super().showEvent(event) 

    def refresh(self):
        self.list.clear()
        self.list.addItems(self.vocab.names)
        self.info.setText(f"{len(self.vocab.names)} categories")

    def add(self):
        ok, msg = self.vocab.add(self.input.text())
        self.message.setText(msg)
        if ok:
            self.input.clear()
            self.refresh()
            self.list.scrollToBottom()
            self.on_change(list(self.vocab.names))

    def remove(self):
        selected = [item.text() for item in self.list.selectedItems()] 
        if not selected:
            self.message.setText("Select one or more categories first")
            return 
        ok, msg = self.vocab.remove(selected)
        self.message.setText(msg)
        if ok:
            self.refresh()
            self.on_change(list(self.vocab.names))

    def reset(self):
        self.vocab.reset()
        self.message.setText("Reset to the default list")
        self.refresh()
        self.on_change(list(self.vocab.names))
