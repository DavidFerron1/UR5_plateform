"""Point d'entrée : python main.py"""

from PyQt6.QtWidgets import QApplication
from ui.main_window import MainWindow
import sys


def main():
    app = QApplication(sys.argv)

    window = MainWindow()
    window.showMaximized()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
