"""Communication avec la loadcell M8128 et filtrage."""

from PyQt6.QtCore import QThread
from PyQt6.QtCore import pyqtSignal
from config import CUTOFF_HZ
from config import FS_LOADCELL
from config import LOADCELL_BUFSIZ
from scipy.signal import butter
from scipy.signal import sosfiltfilt
from socket import AF_INET
from socket import SOCK_STREAM
from socket import socket
import struct


# --- FONCTIONS MATHÉMATIQUES ---


def decode_loadcell_reading(data_raw: bytes):
    """Décode un paquet M8128 en Engineering Units."""
    if len(data_raw) < 31:
        return None
    # Les 6 valeurs sont des float32 little-endian
    ft = struct.unpack("<6f", data_raw[6:30])
    return tuple(float(v) for v in ft)


# --- THREAD LOAD CELL ---


class LoadcellWorker(QThread):
    connected_ok = pyqtSignal()
    connection_failed = pyqtSignal(str)
    reading_updated = pyqtSignal(tuple)

    def __init__(self, host: str, port: int, parent=None):
        super().__init__(parent)
        self.host = host
        self.port = port
        self._running = False
        self.sock = None
        self.inertia_mesure_running = False

    def run(self):
        self.sock = socket(AF_INET, SOCK_STREAM)
        try:
            self.sock.settimeout(2.0)
            self.sock.connect((self.host, self.port))
        except Exception as e:
            self.connection_failed.emit(str(e))
            return
        self._running = True
        self.connected_ok.emit()
        self.sock.send(b"AT+GSD\r\n")

        while self._running:
            try:
                data_raw = self._recv_exact(LOADCELL_BUFSIZ)
                reading = decode_loadcell_reading(data_raw)
                self.reading_updated.emit(reading)
            except Exception as e:
                if self._running:
                    self.connection_failed.emit(str(e))
                break

    def _recv_exact(self, size):
        buf = b""
        while len(buf) < size:
            chunk = self.sock.recv(size - len(buf))
            if not chunk:
                raise ConnectionError("Connexion fermée par le capteur.")
            buf += chunk
        return buf

    def stop_polling(self):
        self._running = False
        if self.sock is not None:
            try:
                self.sock.close()
            except Exception:
                pass
        self.wait()


def low_pass_filter(data, cutoff=CUTOFF_HZ, fs=FS_LOADCELL):
    """Butterworth d'ordre 3, appliqué dans les deux sens (pas de déphasage)."""
    sos = butter(3, cutoff, btype="low", fs=fs, output="sos")
    return sosfiltfilt(sos, data, axis=0)
