import sys
from PySide6.QtWidgets import QApplication
from ui_main import MedicalClassifierWindow


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    window = MedicalClassifierWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()