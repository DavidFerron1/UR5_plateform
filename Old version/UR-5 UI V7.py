from logging import root
import math
import sys, csv, struct
from datetime import datetime, time
from socket import socket, AF_INET, SOCK_STREAM
import time
import threading
import ast
from scipy.spatial.transform import Rotation as R
import asyncio
import traceback
from pathlib import Path
import pandas as pd
from matplotlib.figure import Figure
from scipy.signal import butter, sosfiltfilt, savgol_filter
from scipy.spatial.transform import Rotation
from collections import deque


import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal, QTimer, Qt, pyqtSlot
from PyQt6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QGridLayout,
    QPushButton,
    QLabel,
    QLineEdit,
    QGroupBox,
    QStatusBar,
    QMessageBox,
    QStackedWidget,
    QComboBox,
    QTabWidget,
    QDoubleSpinBox,
    QFormLayout,
    QListWidget,
    QFrame,
    QSlider,
    QProgressBar,
    QFileDialog,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QCheckBox,
    QTextEdit,
    QInputDialog,
)
from PyQt6.QtGui import QFont, QColor
import pyqtgraph as pg
from pyqtgraph.Qt.QtCore import Signal
import pyqtgraph.opengl as gl
import rtde_control
import rtde_receive

from analyses import analyse_aero, analyse_inertie, analyse_loadcell
from calibration_dialog import CalibrationParametersDialog, CalibrationSettings

# --- CONSTANTES ---

STEP_M = 0.01
ANGLE_STEP_RAD = 0.05
ACCELERATION = 0.2
DECCELERATION = 1

MAX_SPEED_M_S = 0.100
MAX_JOINT_SPEED_DEG_S = 30
JOINT_LIMITS_RAD = [(-2 * np.pi, 2 * np.pi)] * 6

DEFAULT_LINEAR_SPEED_MM_S = 20
DEFAULT_JOINT_SPEED_DEG_S = 15
DEFAULT_CALIBRATION_JOINT_SPEED_DEG_S = 30

LOADCELL_HOST_DEFAULT = "192.168.88.108"
LOADCELL_PORT_DEFAULT = 4008
LOADCELL_BUFSIZ = 31
LOADCELL_POLL_MS = 1
AERO_STEP = 1
AERO_START = -20
AERO_STOP = 20

RTDE_INTERVAL_MS = 1


HOME_JOINTS = [
    3.13181214,
    -0.557992295,
    -0.720731653,
    -0.291870851,
    1.569501964,
    0.00628894712,
]

Calibration_point = (
    [0.2, 0.127, 0.798, 0, 0, 0],
    [0.2, 0.127, 0.798, -0.786, 0, 0],
    [0.2, 0.127, 0.798, 0.377, 0, 0],
    [0.2, 0.127, 0.798, 0, -0.786, 0],
    [0.2, 0.127, 0.798, 0, 0.35, 0],
    [0.2, 0.127, 0.798, 0, 0, 0.786],
    [0.2, 0.127, 0.798, 0, 0, 0],
)

Inertia_point = (
    [0.2, 0.127, 0.798, 0, 0, 0],
    [0.2, 0.127, 0.798, -0.786, 0, 0],
    [0.2, 0.127, 0.798, 0.377, 0, 0],
    [0.2, 0.127, 0.798, -0.786, 0, 0],
    [0.2, 0.127, 0.798, 0.377, 0, 0],
    [0.2, 0.127, 0.798, -0.786, 0, 0],
    [0.2, 0.127, 0.798, 0.377, 0, 0],
    [0.2, 0.127, 0.798, -0.786, 0, 0],
    [0.2, 0.127, 0.798, 0.377, 0, 0],
    [0.2, 0.127, 0.798, -0.786, 0, 0],
    [0.2, 0.127, 0.798, 0.377, 0, 0],
    [0.2, 0.127, 0.798, -0.786, 0, 0],
    [0.2, 0.127, 0.798, 0.377, 0, 0],
    [0.2, 0.127, 0.798, 0, 0, 0],
    [0.2, 0.127, 0.798, 0, -0.786, 0],
    [0.2, 0.127, 0.798, 0, 0.35, 0],
    [0.2, 0.127, 0.798, 0, -0.786, 0],
    [0.2, 0.127, 0.798, 0, 0.35, 0],
    [0.2, 0.127, 0.798, 0, -0.786, 0],
    [0.2, 0.127, 0.798, 0, 0.35, 0],
    [0.2, 0.127, 0.798, 0, -0.786, 0],
    [0.2, 0.127, 0.798, 0, 0.35, 0],
    [0.2, 0.127, 0.798, 0, -0.786, 0],
    [0.2, 0.127, 0.798, 0, 0.35, 0],
    [0.2, 0.127, 0.798, 0, -0.786, 0],
    [0.2, 0.127, 0.798, 0, 0.35, 0],
    [0.2, 0.127, 0.798, 0, -0.786, 0],
    [0.2, 0.127, 0.798, 0, 0.35, 0],
    [0.2, 0.127, 0.798, 0, -0.786, 0],
    [0.2, 0.127, 0.798, 0, 0.35, 0],
    [0.2, 0.127, 0.798, 0, 0, 0],
    [0.2, 0.127, 0.798, 0, 0, 0.786],
    [0.2, 0.127, 0.798, 0, 0, 0],
    [0.2, 0.127, 0.798, 0, 0, 0.786],
    [0.2, 0.127, 0.798, 0, 0, 0],
    [0.2, 0.127, 0.798, 0, 0, 0.786],
    [0.2, 0.127, 0.798, 0, 0, 0],
    [0.2, 0.127, 0.798, 0, 0, 0.786],
    [0.2, 0.127, 0.798, 0, 0, 0],
    [0.2, 0.127, 0.798, 0, 0, 0.786],
    [0.2, 0.127, 0.798, 0, 0, 0],
    [0.2, 0.127, 0.798, 0, 0, 0.786],
    [0.2, 0.127, 0.798, 0, 0, 0],
    [0.2, 0.127, 0.798, 0, 0, 0.786],
    [0.2, 0.127, 0.798, 0, 0, 0],
    [0.2, 0.127, 0.798, 0, 0, 0.786],
    [0.2, 0.127, 0.798, 0, 0, 0],
)

Tangage_point = [
    [0.2, 0.127, 0.798, -0.349066, 0, 0],
    [0.2, 0.127, 0.798, -0.340339, 0, 0],
    [0.2, 0.127, 0.798, -0.331613, 0, 0],
    [0.2, 0.127, 0.798, -0.322886, 0, 0],
    [0.2, 0.127, 0.798, -0.314159, 0, 0],
    [0.2, 0.127, 0.798, -0.305433, 0, 0],
    [0.2, 0.127, 0.798, -0.296706, 0, 0],
    [0.2, 0.127, 0.798, -0.287979, 0, 0],
    [0.2, 0.127, 0.798, -0.279253, 0, 0],
    [0.2, 0.127, 0.798, -0.270526, 0, 0],
    [0.2, 0.127, 0.798, -0.261799, 0, 0],
    [0.2, 0.127, 0.798, -0.253073, 0, 0],
    [0.2, 0.127, 0.798, -0.244346, 0, 0],
    [0.2, 0.127, 0.798, -0.235619, 0, 0],
    [0.2, 0.127, 0.798, -0.226893, 0, 0],
    [0.2, 0.127, 0.798, -0.218166, 0, 0],
    [0.2, 0.127, 0.798, -0.209440, 0, 0],
    [0.2, 0.127, 0.798, -0.200713, 0, 0],
    [0.2, 0.127, 0.798, -0.191986, 0, 0],
    [0.2, 0.127, 0.798, -0.183260, 0, 0],
    [0.2, 0.127, 0.798, -0.174533, 0, 0],
    [0.2, 0.127, 0.798, -0.165806, 0, 0],
    [0.2, 0.127, 0.798, -0.157080, 0, 0],
    [0.2, 0.127, 0.798, -0.148353, 0, 0],
    [0.2, 0.127, 0.798, -0.139626, 0, 0],
    [0.2, 0.127, 0.798, -0.130900, 0, 0],
    [0.2, 0.127, 0.798, -0.122173, 0, 0],
    [0.2, 0.127, 0.798, -0.113446, 0, 0],
    [0.2, 0.127, 0.798, -0.104720, 0, 0],
    [0.2, 0.127, 0.798, -0.095993, 0, 0],
    [0.2, 0.127, 0.798, -0.087266, 0, 0],
    [0.2, 0.127, 0.798, -0.078540, 0, 0],
    [0.2, 0.127, 0.798, -0.069813, 0, 0],
    [0.2, 0.127, 0.798, -0.061087, 0, 0],
    [0.2, 0.127, 0.798, -0.052360, 0, 0],
    [0.2, 0.127, 0.798, -0.043633, 0, 0],
    [0.2, 0.127, 0.798, -0.034907, 0, 0],
    [0.2, 0.127, 0.798, -0.026180, 0, 0],
    [0.2, 0.127, 0.798, -0.017453, 0, 0],
    [0.2, 0.127, 0.798, -0.008727, 0, 0],
    [0.2, 0.127, 0.798, 0.000000, 0, 0],
    [0.2, 0.127, 0.798, 0.008727, 0, 0],
    [0.2, 0.127, 0.798, 0.017453, 0, 0],
    [0.2, 0.127, 0.798, 0.026180, 0, 0],
    [0.2, 0.127, 0.798, 0.034907, 0, 0],
    [0.2, 0.127, 0.798, 0.043633, 0, 0],
    [0.2, 0.127, 0.798, 0.052360, 0, 0],
    [0.2, 0.127, 0.798, 0.061087, 0, 0],
    [0.2, 0.127, 0.798, 0.069813, 0, 0],
    [0.2, 0.127, 0.798, 0.078540, 0, 0],
    [0.2, 0.127, 0.798, 0.087266, 0, 0],
    [0.2, 0.127, 0.798, 0.095993, 0, 0],
    [0.2, 0.127, 0.798, 0.104720, 0, 0],
    [0.2, 0.127, 0.798, 0.113446, 0, 0],
    [0.2, 0.127, 0.798, 0.122173, 0, 0],
    [0.2, 0.127, 0.798, 0.130900, 0, 0],
    [0.2, 0.127, 0.798, 0.139626, 0, 0],
    [0.2, 0.127, 0.798, 0.148353, 0, 0],
    [0.2, 0.127, 0.798, 0.157080, 0, 0],
    [0.2, 0.127, 0.798, 0.165806, 0, 0],
    [0.2, 0.127, 0.798, 0.174533, 0, 0],
    [0.2, 0.127, 0.798, 0.183260, 0, 0],
    [0.2, 0.127, 0.798, 0.191986, 0, 0],
    [0.2, 0.127, 0.798, 0.200713, 0, 0],
    [0.2, 0.127, 0.798, 0.209440, 0, 0],
    [0.2, 0.127, 0.798, 0.218166, 0, 0],
    [0.2, 0.127, 0.798, 0.226893, 0, 0],
    [0.2, 0.127, 0.798, 0.235619, 0, 0],
    [0.2, 0.127, 0.798, 0.244346, 0, 0],
    [0.2, 0.127, 0.798, 0.253073, 0, 0],
    [0.2, 0.127, 0.798, 0.261799, 0, 0],
    [0.2, 0.127, 0.798, 0.270526, 0, 0],
    [0.2, 0.127, 0.798, 0.279253, 0, 0],
    [0.2, 0.127, 0.798, 0.287979, 0, 0],
    [0.2, 0.127, 0.798, 0.296706, 0, 0],
    [0.2, 0.127, 0.798, 0.305433, 0, 0],
    [0.2, 0.127, 0.798, 0.314159, 0, 0],
    [0.2, 0.127, 0.798, 0.322886, 0, 0],
    [0.2, 0.127, 0.798, 0.331613, 0, 0],
    [0.2, 0.127, 0.798, 0.340339, 0, 0],
    [0.2, 0.127, 0.798, 0.349066, 0, 0],
]
Yaw_point = [
    [0.2, 0.127, 0.798, 0, 0, -0.349066],
    [0.2, 0.127, 0.798, 0, 0, -0.340339],
    [0.2, 0.127, 0.798, 0, 0, -0.331613],
    [0.2, 0.127, 0.798, 0, 0, -0.322886],
    [0.2, 0.127, 0.798, 0, 0, -0.314159],
    [0.2, 0.127, 0.798, 0, 0, -0.305433],
    [0.2, 0.127, 0.798, 0, 0, -0.296706],
    [0.2, 0.127, 0.798, 0, 0, -0.287979],
    [0.2, 0.127, 0.798, 0, 0, -0.279253],
    [0.2, 0.127, 0.798, 0, 0, -0.270526],
    [0.2, 0.127, 0.798, 0, 0, -0.261799],
    [0.2, 0.127, 0.798, 0, 0, -0.253073],
    [0.2, 0.127, 0.798, 0, 0, -0.244346],
    [0.2, 0.127, 0.798, 0, 0, -0.235619],
    [0.2, 0.127, 0.798, 0, 0, -0.226893],
    [0.2, 0.127, 0.798, 0, 0, -0.218166],
    [0.2, 0.127, 0.798, 0, 0, -0.209440],
    [0.2, 0.127, 0.798, 0, 0, -0.200713],
    [0.2, 0.127, 0.798, 0, 0, -0.191986],
    [0.2, 0.127, 0.798, 0, 0, -0.183260],
    [0.2, 0.127, 0.798, 0, 0, -0.174533],
    [0.2, 0.127, 0.798, 0, 0, -0.165806],
    [0.2, 0.127, 0.798, 0, 0, -0.157080],
    [0.2, 0.127, 0.798, 0, 0, -0.148353],
    [0.2, 0.127, 0.798, 0, 0, -0.139626],
    [0.2, 0.127, 0.798, 0, 0, -0.130900],
    [0.2, 0.127, 0.798, 0, 0, -0.122173],
    [0.2, 0.127, 0.798, 0, 0, -0.113446],
    [0.2, 0.127, 0.798, 0, 0, -0.104720],
    [0.2, 0.127, 0.798, 0, 0, -0.095993],
    [0.2, 0.127, 0.798, 0, 0, -0.087266],
    [0.2, 0.127, 0.798, 0, 0, -0.078540],
    [0.2, 0.127, 0.798, 0, 0, -0.069813],
    [0.2, 0.127, 0.798, 0, 0, -0.061087],
    [0.2, 0.127, 0.798, 0, 0, -0.052360],
    [0.2, 0.127, 0.798, 0, 0, -0.043633],
    [0.2, 0.127, 0.798, 0, 0, -0.034907],
    [0.2, 0.127, 0.798, 0, 0, -0.026180],
    [0.2, 0.127, 0.798, 0, 0, -0.017453],
    [0.2, 0.127, 0.798, 0, 0, -0.008727],
    [0.2, 0.127, 0.798, 0, 0, 0.000000],
    [0.2, 0.127, 0.798, 0, 0, 0.008727],
    [0.2, 0.127, 0.798, 0, 0, 0.017453],
    [0.2, 0.127, 0.798, 0, 0, 0.026180],
    [0.2, 0.127, 0.798, 0, 0, 0.034907],
    [0.2, 0.127, 0.798, 0, 0, 0.043633],
    [0.2, 0.127, 0.798, 0, 0, 0.052360],
    [0.2, 0.127, 0.798, 0, 0, 0.061087],
    [0.2, 0.127, 0.798, 0, 0, 0.069813],
    [0.2, 0.127, 0.798, 0, 0, 0.078540],
    [0.2, 0.127, 0.798, 0, 0, 0.087266],
    [0.2, 0.127, 0.798, 0, 0, 0.095993],
    [0.2, 0.127, 0.798, 0, 0, 0.104720],
    [0.2, 0.127, 0.798, 0, 0, 0.113446],
    [0.2, 0.127, 0.798, 0, 0, 0.122173],
    [0.2, 0.127, 0.798, 0, 0, 0.130900],
    [0.2, 0.127, 0.798, 0, 0, 0.139626],
    [0.2, 0.127, 0.798, 0, 0, 0.148353],
    [0.2, 0.127, 0.798, 0, 0, 0.157080],
    [0.2, 0.127, 0.798, 0, 0, 0.165806],
    [0.2, 0.127, 0.798, 0, 0, 0.174533],
    [0.2, 0.127, 0.798, 0, 0, 0.183260],
    [0.2, 0.127, 0.798, 0, 0, 0.191986],
    [0.2, 0.127, 0.798, 0, 0, 0.200713],
    [0.2, 0.127, 0.798, 0, 0, 0.209440],
    [0.2, 0.127, 0.798, 0, 0, 0.218166],
    [0.2, 0.127, 0.798, 0, 0, 0.226893],
    [0.2, 0.127, 0.798, 0, 0, 0.235619],
    [0.2, 0.127, 0.798, 0, 0, 0.244346],
    [0.2, 0.127, 0.798, 0, 0, 0.253073],
    [0.2, 0.127, 0.798, 0, 0, 0.261799],
    [0.2, 0.127, 0.798, 0, 0, 0.270526],
    [0.2, 0.127, 0.798, 0, 0, 0.279253],
    [0.2, 0.127, 0.798, 0, 0, 0.287979],
    [0.2, 0.127, 0.798, 0, 0, 0.296706],
    [0.2, 0.127, 0.798, 0, 0, 0.305433],
    [0.2, 0.127, 0.798, 0, 0, 0.314159],
    [0.2, 0.127, 0.798, 0, 0, 0.322886],
    [0.2, 0.127, 0.798, 0, 0, 0.331613],
    [0.2, 0.127, 0.798, 0, 0, 0.340339],
    [0.2, 0.127, 0.798, 0, 0, 0.349066],
]
Roulis_point = [
    [0.2, 0.127, 0.798, 0, -0.349066, 0],
    [0.2, 0.127, 0.798, 0, -0.340339, 0],
    [0.2, 0.127, 0.798, 0, -0.331613, 0],
    [0.2, 0.127, 0.798, 0, -0.322886, 0],
    [0.2, 0.127, 0.798, 0, -0.314159, 0],
    [0.2, 0.127, 0.798, 0, -0.305433, 0],
    [0.2, 0.127, 0.798, 0, -0.296706, 0],
    [0.2, 0.127, 0.798, 0, -0.287979, 0],
    [0.2, 0.127, 0.798, 0, -0.279253, 0],
    [0.2, 0.127, 0.798, 0, -0.270526, 0],
    [0.2, 0.127, 0.798, 0, -0.261799, 0],
    [0.2, 0.127, 0.798, 0, -0.253073, 0],
    [0.2, 0.127, 0.798, 0, -0.244346, 0],
    [0.2, 0.127, 0.798, 0, -0.235619, 0],
    [0.2, 0.127, 0.798, 0, -0.226893, 0],
    [0.2, 0.127, 0.798, 0, -0.218166, 0],
    [0.2, 0.127, 0.798, 0, -0.209440, 0],
    [0.2, 0.127, 0.798, 0, -0.200713, 0],
    [0.2, 0.127, 0.798, 0, -0.191986, 0],
    [0.2, 0.127, 0.798, 0, -0.183260, 0],
    [0.2, 0.127, 0.798, 0, -0.174533, 0],
    [0.2, 0.127, 0.798, 0, -0.165806, 0],
    [0.2, 0.127, 0.798, 0, -0.157080, 0],
    [0.2, 0.127, 0.798, 0, -0.148353, 0],
    [0.2, 0.127, 0.798, 0, -0.139626, 0],
    [0.2, 0.127, 0.798, 0, -0.130900, 0],
    [0.2, 0.127, 0.798, 0, -0.122173, 0],
    [0.2, 0.127, 0.798, 0, -0.113446, 0],
    [0.2, 0.127, 0.798, 0, -0.104720, 0],
    [0.2, 0.127, 0.798, 0, -0.095993, 0],
    [0.2, 0.127, 0.798, 0, -0.087266, 0],
    [0.2, 0.127, 0.798, 0, -0.078540, 0],
    [0.2, 0.127, 0.798, 0, -0.069813, 0],
    [0.2, 0.127, 0.798, 0, -0.061087, 0],
    [0.2, 0.127, 0.798, 0, -0.052360, 0],
    [0.2, 0.127, 0.798, 0, -0.043633, 0],
    [0.2, 0.127, 0.798, 0, -0.034907, 0],
    [0.2, 0.127, 0.798, 0, -0.026180, 0],
    [0.2, 0.127, 0.798, 0, -0.017453, 0],
    [0.2, 0.127, 0.798, 0, -0.008727, 0],
    [0.2, 0.127, 0.798, 0, 0.000000, 0],
    [0.2, 0.127, 0.798, 0, 0.008727, 0],
    [0.2, 0.127, 0.798, 0, 0.017453, 0],
    [0.2, 0.127, 0.798, 0, 0.026180, 0],
    [0.2, 0.127, 0.798, 0, 0.034907, 0],
    [0.2, 0.127, 0.798, 0, 0.043633, 0],
    [0.2, 0.127, 0.798, 0, 0.052360, 0],
    [0.2, 0.127, 0.798, 0, 0.061087, 0],
    [0.2, 0.127, 0.798, 0, 0.069813, 0],
    [0.2, 0.127, 0.798, 0, 0.078540, 0],
    [0.2, 0.127, 0.798, 0, 0.087266, 0],
    [0.2, 0.127, 0.798, 0, 0.095993, 0],
    [0.2, 0.127, 0.798, 0, 0.104720, 0],
    [0.2, 0.127, 0.798, 0, 0.113446, 0],
    [0.2, 0.127, 0.798, 0, 0.122173, 0],
    [0.2, 0.127, 0.798, 0, 0.130900, 0],
    [0.2, 0.127, 0.798, 0, 0.139626, 0],
    [0.2, 0.127, 0.798, 0, 0.148353, 0],
    [0.2, 0.127, 0.798, 0, 0.157080, 0],
    [0.2, 0.127, 0.798, 0, 0.165806, 0],
    [0.2, 0.127, 0.798, 0, 0.174533, 0],
    [0.2, 0.127, 0.798, 0, 0.183260, 0],
    [0.2, 0.127, 0.798, 0, 0.191986, 0],
    [0.2, 0.127, 0.798, 0, 0.200713, 0],
    [0.2, 0.127, 0.798, 0, 0.209440, 0],
    [0.2, 0.127, 0.798, 0, 0.218166, 0],
    [0.2, 0.127, 0.798, 0, 0.226893, 0],
    [0.2, 0.127, 0.798, 0, 0.235619, 0],
    [0.2, 0.127, 0.798, 0, 0.244346, 0],
    [0.2, 0.127, 0.798, 0, 0.253073, 0],
    [0.2, 0.127, 0.798, 0, 0.261799, 0],
    [0.2, 0.127, 0.798, 0, 0.270526, 0],
    [0.2, 0.127, 0.798, 0, 0.279253, 0],
    [0.2, 0.127, 0.798, 0, 0.287979, 0],
    [0.2, 0.127, 0.798, 0, 0.296706, 0],
    [0.2, 0.127, 0.798, 0, 0.305433, 0],
    [0.2, 0.127, 0.798, 0, 0.314159, 0],
    [0.2, 0.127, 0.798, 0, 0.322886, 0],
    [0.2, 0.127, 0.798, 0, 0.331613, 0],
    [0.2, 0.127, 0.798, 0, 0.340339, 0],
    [0.2, 0.127, 0.798, 0, 0.349066, 0],
]

POSITION_MESURE = [0.2, 0.127, 0.798]


def points_balayage(axe, debut_deg, fin_deg, pas_deg):
    """axe : 0 = Rx (tangage), 1 = Ry (roulis), 2 = Rz (lacet)."""
    points = []
    for angle in np.arange(debut_deg, fin_deg + 1e-6, pas_deg):
        rotation = [0.0, 0.0, 0.0]
        rotation[axe] = math.radians(angle)
        points.append(POSITION_MESURE + rotation)
    return points


UR5_DH_A = [0, -0.42500, -0.39225, 0, 0, 0]
UR5_DH_D = [0.089159, 0, 0, 0.10915, 0.09465, 0.0823]
UR5_DH_ALPHA = [np.pi / 2, 0, 0, np.pi / 2, -np.pi / 2, 0]


R_LC_TO_TCP = np.array(
    [
        [0.99969, -0.02403, -0.00586],
        [0.02429, 0.99855, 0.04811],
        [0.00469, -0.04824, 0.99882],
    ]
)

# ---------- Soufflerie ----------
V_VENT = 8.8  # m/s ; ignorée si le CSV contient une colonne "V_vent"
RHO = 1.20  # kg/m³

# ---------- Avion ----------
S_REF = 0.11025  # surface alaire (m²)
C_REF = 0.1613  # corde moyenne (m)
B_REF = 0.70  # envergure (m)

# --- FONCTIONS MATHÉMATIQUES ---


def decode_loadcell_reading(data_raw: bytes):
    """Décode un paquet M8128 en Engineering Units."""
    if len(data_raw) < 31:
        return None
    # Les 6 valeurs sont des float32 little-endian
    ft = struct.unpack("<6f", data_raw[6:30])
    return tuple(float(v) for v in ft)


def dh_transform(a, d, alpha, theta):
    ct, st = np.cos(theta), np.sin(theta)
    ca, sa = np.cos(alpha), np.sin(alpha)

    return np.array(
        [
            [ct, -st * ca, st * sa, a * ct],
            [st, ct * ca, -ct * sa, a * st],
            [0, sa, ca, d],
            [0, 0, 0, 1],
        ]
    )


def ur5_joint_positions(joint_angles):
    T = np.eye(4)
    positions = [T[:3, 3].copy()]
    for i in range(6):
        T = T @ dh_transform(UR5_DH_A[i], UR5_DH_D[i], UR5_DH_ALPHA[i], joint_angles[i])
        positions.append(T[:3, 3].copy())

    return np.array(positions)


def rotvec_to_matrix(rv):
    rv = np.asarray(rv, dtype=float)
    theta = np.linalg.norm(rv)
    if theta < 1e-12:
        return np.eye(3)
    k = rv / theta
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])

    return np.eye(3) + np.sin(theta) * K + (1 - np.cos(theta)) * (K @ K)


def matrix_to_rotvec(R):
    theta = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
    if theta < 1e-12:
        return np.zeros(3)
    axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (
        2 * np.sin(theta)
    )

    return theta * axis


def rotation_matrix_to_euler_xyz(R):
    sy = np.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
    singular = sy < 1e-6
    if not singular:
        x = np.arctan2(R[2, 1], R[2, 2])
        y = np.arctan2(-R[2, 0], sy)
        z = np.arctan2(R[1, 0], R[0, 0])
    else:
        x = np.arctan2(-R[1, 2], R[1, 1])
        y = np.arctan2(-R[2, 0], sy)
        z = 0

    return np.array([x, y, z])


def elementary_rotation(axis_index, angle):
    c, s = np.cos(angle), np.sin(angle)
    if axis_index == 0:
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis_index == 1:
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])

    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


# --- THREAD DE CONNEXION RTDE CONTROL ---


class ConnectWorker(QThread):
    connected_ok = pyqtSignal(object)
    connection_failed = pyqtSignal(str)
    connection_lost = pyqtSignal(str)

    def __init__(self, robot_ip, lock, parent=None):
        super().__init__(parent)
        self.robot_ip = robot_ip
        self.lock = lock
        self.is_running = False
        self.rtde_c = None

    def run(self):
        self.is_running = True
        try:
            self.rtde_c = rtde_control.RTDEControlInterface(
                self.robot_ip, frequency=125
            )
            self.rtde_c.setWatchdog(min_frequency=1.0)
            self.rtde_c.setTcp([0, 0, 0, 0, 0, 0])
        except Exception as e:
            self.connection_failed.emit(str(e))
            return

        self.connected_ok.emit(self.rtde_c)

        while self.is_running:
            try:
                with self.lock:
                    self.rtde_c.kickWatchdog()
            except Exception as e:
                self.connection_lost.emit(str(e))
                break
            self.msleep(100)

    def stop(self):
        self.is_running = False
        self.wait()


# --- THREAD DE LECTURE RTDE ---


class RTDEReceiveWorker(QThread):
    data_updated = pyqtSignal(object, object, object, float)
    connection_failed = pyqtSignal(str)
    connection_lost = pyqtSignal(str)
    rpm_updated = pyqtSignal(float)

    def __init__(self, robot_ip, parent=None):
        super().__init__(parent)
        self.robot_ip = robot_ip
        self.running = False
        self.rtde_r = None
        self.rpm_ppr = 1  # À ajuster selon ton capteur
        self.di0_previous = False
        self.di0_pulses = deque()
        self.rpm_window = 0.5

    def run(self):
        rpm = 0
        try:
            self.rtde_r = rtde_receive.RTDEReceiveInterface(
                self.robot_ip, frequency=500
            )
            self.running = True

        except Exception as e:
            self.connection_failed.emit(str(e))
            return

        while self.running:

            try:
                pose = self.rtde_r.getActualTCPPose()
                joints = self.rtde_r.getActualQ()
                speed = self.rtde_r.getActualTCPSpeed()
                connected = self.rtde_r.isConnected()

                if not connected:
                    raise ConnectionError("Connexion perdue avec le robot.")
                self.data_updated.emit(pose, joints, speed, rpm)

            except Exception as e:
                print("CONNEXION PERDUE .....................")
                print(e)
                self.connection_lost.emit(str(e))
                self.running = False
                break
            di0 = self.rtde_r.getDigitalInState(0)
            now = time.perf_counter()

            # Détection du front montant
            if di0 and not self.di0_previous:
                self.di0_pulses.append(now)

            self.di0_previous = di0

            # Retirer les impulsions de plus d'une seconde
            while self.di0_pulses and now - self.di0_pulses[0] > self.rpm_window:
                self.di0_pulses.popleft()

            # Calcul du RPM
            rpm = len(self.di0_pulses) / self.rpm_ppr * 120

            self.rpm_updated.emit(rpm)

    def stop(self):
        self.running = False
        self.wait()


# --- THREAD POUR LES COMMANDES ROBOT ---


class ActionWorker(QThread):
    finished_ok = pyqtSignal()
    failed = pyqtSignal(str)

    def __init__(self, fn, rtde_c, lock, wait_async=False, parent=None):
        super().__init__(parent)
        self.fn, self.rtde_c, self.lock, self.wait_async = fn, rtde_c, lock, wait_async

    def run(self):
        try:
            with self.lock:
                self.fn()  # retourne tout de suite si asynchronous=True
            if self.wait_async:
                while True:
                    with self.lock:
                        progress = self.rtde_c.getAsyncOperationProgress()
                    if progress < 0:  # plus d'opération en cours
                        break
                    self.msleep(20)
        except Exception as e:
            self.failed.emit(str(e))
            return
        self.finished_ok.emit()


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


class InertiaMesure(QThread):
    inertia_done = pyqtSignal()

    def __init__(self, rtde_c, lock, vitesse_cible, acceleration_cible, parent=None):
        super().__init__(parent)
        self.rtde_c, self.lock = rtde_c, lock
        self._last_tcp_speed = None
        self.vitesse_cible = vitesse_cible
        self.acceleration_cible = acceleration_cible

    @pyqtSlot(object, object, object)
    def on_tcp(self, pose, joints, speed):  # reçoit RTDEReceiveWorker.data_updated
        self._last_tcp_speed = np.linalg.norm(speed[3:])

    def run(self):

        for point in Inertia_point:
            if self.isInterruptionRequested():
                return
            with self.lock:
                self.rtde_c.moveL(
                    point,
                    self.vitesse_cible,
                    self.acceleration_cible,  # accélération
                    True,
                )  # Mettre asychone pour ne pas block l'utilisation du self.rtde_c
            self.msleep(300)
            while self._last_tcp_speed > 0.01:
                self.msleep(100)
        self.inertia_done.emit()


class AeroMesure(QThread):
    Mesure_aero_done = pyqtSignal()

    def __init__(self, type, rtde_c, lock, parent=None):
        super().__init__(parent)
        self.rtde_c, self.lock, self.type = rtde_c, lock, type
        self._last_tcp_speed = None

    @pyqtSlot(object, object, object)
    def on_tcp(self, pose, joints, speed):  # reçoit RTDEReceiveWorker.data_updated
        self._last_tcp_speed = np.linalg.norm(speed[3:])

    def run(self):
        axe = self.type - 1  # type 1, 2, 3 -> Rx, Ry, Rz
        for point in points_balayage(axe, AERO_START, AERO_STOP, AERO_STEP):
            if self.isInterruptionRequested():
                return
            with self.lock:
                self.rtde_c.moveL(
                    point,
                    math.radians(DEFAULT_CALIBRATION_JOINT_SPEED_DEG_S),
                    ACCELERATION,
                    True,
                )  # Mettre asychone pour ne pas block l'utilisation du self.rtde_c
            self.msleep(300)
            while self._last_tcp_speed > 0:
                self.msleep(100)
                if self.isInterruptionRequested():
                    return
            if self.isInterruptionRequested():
                return
            self.msleep(3000)
        self.Mesure_aero_done.emit()


class LoadcellTare(QThread):
    Calibration_Data = pyqtSignal(object, object, object, object)

    def __init__(self, rtde_c, lock, parent=None):
        super().__init__(parent)
        self.rtde_c, self.lock = rtde_c, lock
        self.Calibration_Done = []
        self.LoadCell_Data = []
        self.TCP_horientation = []
        self._last_reading = None
        self._last_tcp = None
        self._last_tcp_speed = None
        self.second_pass = False

    @pyqtSlot(tuple)
    def on_reading(self, data):  # reçoit LoadcellWorker.reading_updated(tuple)
        self._last_reading = data

    @pyqtSlot(object, object, object)
    def on_tcp(self, pose, joints, speed):  # reçoit RTDEReceiveWorker.data_updated
        self._last_tcp = pose
        self._last_tcp_speed = np.linalg.norm(speed[0:3])

    def run(self):
        if self.second_pass:
            self._run_with_object()
        else:
            self._run_empty()

    def _run_empty(self):
        self.LoadCell_Data = []
        self.TCP_horientation = []
        for point in Calibration_point:
            if self.isInterruptionRequested():
                return
            with self.lock:
                joint_pose = self.rtde_c.getInverseKinematics(point)
            with self.lock:
                self.rtde_c.moveJ(
                    joint_pose,
                    math.radians(DEFAULT_CALIBRATION_JOINT_SPEED_DEG_S),
                    ACCELERATION,
                    True,
                )  # Mettre asychone pour ne pas block l'utilisation du self.rtde_c
            self.msleep(500)
            while self._last_tcp_speed > 0:
                if self.isInterruptionRequested():
                    return
                self.msleep(1000)
            self.msleep(300)
            self.LoadCell_Data.append(self._last_reading)
            self.TCP_horientation.append(self._last_tcp[3:])
        global R_LC_TO_TCP
        R_LC_TO_TCP = self.calc_R_LC_TO_TCP(self.LoadCell_Data, self.TCP_horientation)
        print(R_LC_TO_TCP)
        self.b_f, self.w, self.b_t, self.r = estimer_biais_et_gravite(
            self.LoadCell_Data, self.TCP_horientation
        )
        self.Calibration_Data.emit(self.b_f, self.w, self.b_t, self.r)

    def _run_with_object(self):
        self.LoadCell_Data = []
        self.TCP_horientation = []
        for point in Calibration_point:
            if self.isInterruptionRequested():
                return
            with self.lock:
                joint_pose = self.rtde_c.getInverseKinematics(point)
            with self.lock:
                self.rtde_c.moveJ(
                    joint_pose,
                    math.radians(DEFAULT_CALIBRATION_JOINT_SPEED_DEG_S),
                    ACCELERATION,
                    True,
                )  # Mettre asychone pour ne pas block l'utilisation du self.rtde_c
            self.msleep(500)
            while self._last_tcp_speed > 0:
                if self.isInterruptionRequested():
                    return
                self.msleep(1000)
            self.msleep(300)
            self.LoadCell_Data.append(self.Data_transformation())
            self.TCP_horientation.append(self._last_tcp[3:])
        self.b_f, self.w, self.b_t, self.r = estimer_biais_et_gravite(
            self.LoadCell_Data, self.TCP_horientation
        )
        self.Calibration_Data.emit(self.b_f, self.w, self.b_t, self.r)

    def Data_transformation(self):
        R_bt = R.from_rotvec(self._last_tcp[3:6]).as_matrix()
        g = R_LC_TO_TCP.T @ R_bt.T @ self.w
        F = np.array(self._last_reading[:3]) - self.b_f - g
        M = np.array(self._last_reading[3:6]) - self.b_t - np.cross(self.r, g)
        return np.concatenate([F, M])  # dans le repère loadcell

    def calc_R_LC_TO_TCP(self, lectures, rotvecs):
        F = np.asarray(lectures, float)[:, :3]
        R_bt = R.from_rotvec(np.asarray(rotvecs, float)).as_matrix()
        g_tcp = np.einsum(
            "nji,j->ni", R_bt, [0.0, 0.0, -1.0]
        )  # gravité dans le repère TCP
        Fc, gc = F - F.mean(0), g_tcp - g_tcp.mean(0)  # centrage = élimine le biais
        U, _, Vt = np.linalg.svd(Fc.T @ gc)
        d = np.sign(np.linalg.det(U @ Vt))
        R_tcp_to_lc = U @ np.diag([1, 1, d]) @ Vt
        return R_tcp_to_lc.T


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


# --- MAIN ---
def estimer_biais_et_gravite(lectures, rotvecs):
    """
    lectures : liste de [Fx, Fy, Fz, Mx, My, Mz] statiques (repère loadcell)
    rotvecs  : liste de pose[3:6] correspondantes
    Retourne b_f, w (repère base), b_t, r (centre de masse, repère loadcell)
    """
    # --- Forces : f = b_f + M w ---
    A, y, Ms = [], [], []
    for f, rv in zip(lectures, rotvecs):
        R_bt = R.from_rotvec(rv).as_matrix()
        M = R_LC_TO_TCP.T @ R_bt.T
        Ms.append(M)
        A.append(np.hstack([np.eye(3), M]))
        y.append(np.asarray(f[:3], dtype=float))
    X, *_ = np.linalg.lstsq(np.vstack(A), np.concatenate(y), rcond=None)
    b_f, w = X[:3], X[3:]

    # --- Couples : m = b_t + r x (M w) = b_t - skew(M w) r ---
    A_t, y_t = [], []
    for f, M in zip(lectures, Ms):
        f_g = M @ w  # gravité dans le repère loadcell
        A_t.append(np.hstack([np.eye(3), -skew(f_g)]))
        y_t.append(np.asarray(f[3:6], dtype=float))
    X_t, *_ = np.linalg.lstsq(np.vstack(A_t), np.concatenate(y_t), rcond=None)
    b_t, r = X_t[:3], X_t[3:]

    return b_f, w, b_t, r


# ============================================================
# OUTILS COMMUNS
# ============================================================

FS_LOADCELL = 1000  # Hz
CUTOFF_HZ = 5  # passe-bas loadcell (Hz)

CHANNELS = ["Fx", "Fy", "Fz", "Tx", "Ty", "Tz"]
LINEAR_VELOCITIES = ["Vx", "Vy", "Vz"]
ANGULAR_VELOCITIES = ["Vrx", "Vry", "Vrz"]
POSITION_COLUMNS = ["X", "Y", "Z"]
ORIENTATION_COLUMNS = ["Rx", "Ry", "Rz"]
ROBOT_COLUMNS = (
    LINEAR_VELOCITIES + ANGULAR_VELOCITIES + POSITION_COLUMNS + ORIENTATION_COLUMNS
)


def low_pass_filter(data, cutoff=CUTOFF_HZ, fs=FS_LOADCELL):
    """Butterworth d'ordre 3, appliqué dans les deux sens (pas de déphasage)."""
    sos = butter(3, cutoff, btype="low", fs=fs, output="sos")
    return sosfiltfilt(sos, data, axis=0)


class AnalyseThread(QThread):
    """Exécute une fonction de traitement dans un thread séparé."""

    termine = pyqtSignal(str)  # message de succès
    erreur = pyqtSignal(str)  # message d'erreur (traceback)

    def __init__(self, fonction, chemin_csv: str, nom: str, parent=None):
        super().__init__(parent)
        self.fonction = fonction
        self.chemin_csv = chemin_csv
        self.nom = nom

    def run(self):
        try:
            dossier = str(Path(self.chemin_csv).parent)
            self.fonction(self.chemin_csv, dossier, V_VENT, RHO, S_REF, C_REF, B_REF)
            self.termine.emit(
                f"{self.nom} terminée. Graphiques enregistrés dans : {dossier}"
            )
        except Exception:
            self.erreur.emit(traceback.format_exc())


# --- HEADER ---


class HeaderBar(QFrame):
    reconnect_requested = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setStyleSheet("background-color:#263238;")

        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 8)

        self.title_label = QLabel("")
        self.title_label.setStyleSheet("color:white;font-weight:bold;font-size:16px;")

        layout.addWidget(self.title_label)
        layout.addStretch()

        self.status_label = QLabel("● Disconnected")
        self.status_label.setStyleSheet("color:#ef5350;font-weight:bold;")

        layout.addWidget(self.status_label)

        self.reconnect_btn = QPushButton("Reconnecter")
        self.reconnect_btn.setVisible(False)
        self.reconnect_btn.clicked.connect(self.reconnect_requested.emit)

        layout.addWidget(self.reconnect_btn)

    def set_title(self, title):
        self.title_label.setText(title)

    def set_connected(self, connected, robot_ip=""):
        if connected:
            self.status_label.setText(f"● Connected ({robot_ip})")
            self.status_label.setStyleSheet("color:#66bb6a;font-weight:bold;")
            self.reconnect_btn.setVisible(False)

        else:
            self.status_label.setText("● Disconnected")
            self.status_label.setStyleSheet("color:#ef5350;font-weight:bold;")

    def set_connection_lost(self, robot_ip=""):
        self.status_label.setText("● Connexion lost")
        self.status_label.setStyleSheet("color:#ffa726;font-weight:bold;")
        self.reconnect_btn.setVisible(True)


# --- PAGE CONNEXION ---


class ConnectionPage(QWidget):
    connect_requested = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)

        layout = QVBoxLayout(self)
        layout.addStretch()
        box = QGroupBox("Connexion au robot")
        box.setMaximumWidth(500)
        form = QFormLayout(box)
        self.ip_input = QLineEdit("192.168.88.24")
        form.addRow("IP du robot :", self.ip_input)

        self.connect_btn = QPushButton("Se connecter")
        self.connect_btn.clicked.connect(
            lambda: self.connect_requested.emit(self.ip_input.text().strip())
        )

        form.addRow(self.connect_btn)
        self.info_label = QLabel("")
        self.info_label.setWordWrap(True)
        form.addRow(self.info_label)

        layout.addWidget(box, alignment=Qt.AlignmentFlag.AlignHCenter)
        layout.addStretch()

    def set_status(self, message):
        self.info_label.setText(message)

    def set_connecting(self, connecting):
        self.connect_btn.setEnabled(not connecting)


# --- PAGE JOG ---


class JogPage(QWidget):
    action_requested = pyqtSignal(object)
    freehand_toggled = pyqtSignal(bool)
    tcp_selected = pyqtSignal(list)
    capture_requested = pyqtSignal()
    request_ik = pyqtSignal(list)
    CHANNELS = ["X", "Y", "Z", "Rx", "Ry", "Rz"]

    def __init__(self, parent=None):
        super().__init__(parent)
        self.current_pose = None
        self.current_joints = None
        self.freehand_active = False
        self.busy = False

        self.linear_speed_m_s = DEFAULT_LINEAR_SPEED_MM_S / 1000
        self.joint_speed_rad_s = float(np.radians(DEFAULT_JOINT_SPEED_DEG_S))

        self.jog_frame = "base"
        self.control_mode = "position"
        self._active_velocity = None
        self._pending_hold_action = None

        # Orientation de référence utilisée pour le tare
        self.tcp_reference_matrix = np.eye(3)

        self.hold_timer = QTimer(self)
        self.hold_timer.setInterval(150)
        self.hold_timer.timeout.connect(self._on_hold_tick)

        root = QHBoxLayout(self)
        controls = QVBoxLayout()

        top = QHBoxLayout()
        top.addWidget(QLabel("TCP actif :"))

        self.tcp_combo = QComboBox()
        self.tcp_combo.addItem("Par défaut (bride)", [0, 0, 0, 0, 0, 0])
        self.tcp_combo.currentIndexChanged.connect(self._on_tcp_combo_changed)
        top.addWidget(self.tcp_combo, 1)

        top.addWidget(QLabel("Repère :"))

        self.frame_combo = QComboBox()
        self.frame_combo.addItem("Base", "base")
        self.frame_combo.addItem("Outil (TCP)", "tool")
        self.frame_combo.currentIndexChanged.connect(self._on_frame_combo_changed)
        top.addWidget(self.frame_combo)

        top.addWidget(QLabel("Mode :"))

        self.mode_combo = QComboBox()
        self.mode_combo.addItem("Position", "position")
        self.mode_combo.addItem("Vitesse", "velocity")
        self.mode_combo.currentIndexChanged.connect(self._on_mode_combo_changed)
        top.addWidget(self.mode_combo)

        self.home_btn = QPushButton("Go Home")
        self.home_btn.clicked.connect(self._on_home_clicked)
        top.addWidget(self.home_btn)

        controls.addLayout(top)

        speed_box = QGroupBox("Vitesse max")
        speed = QGridLayout(speed_box)
        speed.addWidget(QLabel("Linéaire :"), 0, 0)

        self.linear_speed_slider = QSlider(Qt.Orientation.Horizontal)
        self.linear_speed_slider.setRange(1, int(MAX_SPEED_M_S * 1000))
        self.linear_speed_slider.setValue(DEFAULT_LINEAR_SPEED_MM_S)
        self.linear_speed_slider.valueChanged.connect(self._on_linear_speed_changed)
        speed.addWidget(self.linear_speed_slider, 0, 1)

        self.linear_speed_label = QLabel(f"{DEFAULT_LINEAR_SPEED_MM_S} mm/s")
        speed.addWidget(self.linear_speed_label, 0, 2)

        speed.addWidget(QLabel("Articulaire :"), 1, 0)
        self.joint_speed_slider = QSlider(Qt.Orientation.Horizontal)
        self.joint_speed_slider.setRange(1, MAX_JOINT_SPEED_DEG_S)
        self.joint_speed_slider.setValue(DEFAULT_JOINT_SPEED_DEG_S)
        self.joint_speed_slider.valueChanged.connect(self._on_joint_speed_changed)
        speed.addWidget(self.joint_speed_slider, 1, 1)

        self.joint_speed_label = QLabel(f"{DEFAULT_JOINT_SPEED_DEG_S} °/s")
        speed.addWidget(self.joint_speed_label, 1, 2)
        controls.addWidget(speed_box)

        self.tabs = QTabWidget()
        self.tabs.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
        )
        self.tabs.addTab(self._build_tcp_tab(), "TCP")
        self.tabs.addTab(self._build_joint_tab(), "Joint")
        self.tabs.addTab(self._build_freehand_tab(), "Freehand")
        self.tabs.addTab(self._build_GoTo_tab(), "Go To")

        controls.addWidget(self.tabs, 1)
        controls.addWidget(self._build_joint_limits_box())

        # LECTURE ET VISUALISATION
        reading = QVBoxLayout()

        box = QGroupBox("Lecture live")
        box.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        grid = QGridLayout(box)
        self.reading_labels = {}

        for i, ch in enumerate(self.CHANNELS):
            axis = QLabel(ch)
            axis.setStyleSheet("font-weight:bold;font-size:16px;")
            grid.addWidget(axis, 0, i)
            lbl = QLabel("—")
            lbl.setFont(QFont("Monospace", 16))
            grid.addWidget(lbl, 1, i)
            self.reading_labels[ch] = lbl

        reading.addWidget(box)
        reading.addWidget(self._build_tcp_angles_box())

        # VUE 3D
        self.gl_view = gl.GLViewWidget()
        self.gl_view.setMinimumSize(0, 0)
        self.gl_view.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self.gl_view.setCameraPosition(distance=3, elevation=20, azimuth=45)

        floor = gl.GLGridItem()
        floor.setSize(1.5, 1.5)
        floor.setSpacing(0.1, 0.1)
        self.gl_view.addItem(floor)

        self.arm_line = gl.GLLinePlotItem(
            pos=np.zeros((7, 3)), color=(0.1, 0.5, 0.9, 1), width=4, antialias=True
        )
        self.gl_view.addItem(self.arm_line)

        self.joint_points = gl.GLScatterPlotItem(
            pos=np.zeros((7, 3)), color=(0.9, 0.2, 0.2, 1), size=10
        )
        self.gl_view.addItem(self.joint_points)

        self.GoTo_point = gl.GLScatterPlotItem(
            pos=[self.spin_boxes[axis].value() for axis in ["X", "Y", "Z"]],
            color=(0.9, 0.2, 0.2, 1),
            size=15,
        )
        self.gl_view.addItem(self.GoTo_point)

        reading.addWidget(self.gl_view)
        root.addLayout(controls, 2)
        root.addLayout(reading, 8)

        self.set_controls_enabled(False)

    # ONGLETS JOG
    def _build_tcp_tab(self):
        w = QWidget()
        grid = QGridLayout(w)
        self.tcp_jog_buttons = []
        for i, axis in enumerate(["X", "Y", "Z", "RX", "RY", "RZ"]):
            label = QLabel(axis)
            label.setStyleSheet("font-size:18px;")
            grid.addWidget(label, i, 0)

            minus = QPushButton("−")
            plus = QPushButton("+")
            minus.setStyleSheet("font-size:18px;")
            plus.setStyleSheet("font-size:18px;")
            minus.setMinimumSize(0, 0)
            plus.setMinimumSize(0, 0)

            minus.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

            plus.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

            minus.pressed.connect(lambda a=i: self._on_jog_pressed("tcp", a, -1))
            minus.released.connect(self._on_jog_released)
            plus.pressed.connect(lambda a=i: self._on_jog_pressed("tcp", a, 1))
            plus.released.connect(self._on_jog_released)
            grid.addWidget(minus, i, 1)
            grid.addWidget(plus, i, 2)
            self.tcp_jog_buttons += [minus, plus]

        return w

    def _build_joint_tab(self):
        w = QWidget()
        grid = QGridLayout(w)

        self.joint_jog_buttons = []

        for i in range(6):
            label = QLabel(f"J{i + 1}")
            label.setStyleSheet("font-size:18px;")
            grid.addWidget(label, i, 0)
            minus = QPushButton("−")
            plus = QPushButton("+")
            minus.setStyleSheet("font-size:18px;")
            plus.setStyleSheet("font-size:18px;")

            minus.setMinimumSize(0, 0)
            plus.setMinimumSize(0, 0)

            minus.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

            plus.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

            minus.pressed.connect(lambda a=i: self._on_jog_pressed("joint", a, -1))
            minus.released.connect(self._on_jog_released)
            plus.pressed.connect(lambda a=i: self._on_jog_pressed("joint", a, 1))
            plus.released.connect(self._on_jog_released)
            grid.addWidget(minus, i, 1)
            grid.addWidget(plus, i, 2)
            self.joint_jog_buttons += [minus, plus]

        return w

    def _build_freehand_tab(self):
        w = QWidget()
        layout = QVBoxLayout(w)
        info = QLabel(
            "En mode freehand, le robot relâche ses freins "
            "et compense la gravité — tu peux le déplacer "
            "directement à la main.\n"
            "Désactive le mode avant de reprendre le contrôle logiciel."
        )
        info.setWordWrap(True)
        layout.addWidget(info)

        self.freehand_btn = QPushButton("Activer le mode freehand")
        self.freehand_btn.setCheckable(True)
        self.freehand_btn.clicked.connect(self._on_freehand_toggled)
        layout.addWidget(self.freehand_btn)
        layout.addStretch()

        return w

    def _build_GoTo_tab(self):
        w = QWidget()

        form = QFormLayout(w)

        self.spin_boxes = {}
        self.tcp_goto_buttons = []
        for axis in ["X", "Y", "Z", "RX", "RY", "RZ"]:
            spin = QDoubleSpinBox()
            spin.setDecimals(4)
            spin.setRange(-3.5, 3.5)
            spin.setSingleStep(0.001)
            form.addRow(f"{axis} :", spin)
            self.spin_boxes[axis] = spin

        button = QPushButton("Capturer la pose actuelle")
        button.clicked.connect(self.capture_requested.emit)
        form.addRow(button)

        button2 = QPushButton("Go To!")
        button2.clicked.connect(self._emit_GoTo_command)
        form.addRow(button2)
        self.tcp_goto_buttons += [button, button2]
        return w

    # --- LIMITES JOINTS ---
    def _build_joint_limits_box(self):
        box = QGroupBox("Angles des joints vs limites")
        grid = QGridLayout(box)
        self.joint_limit_bars = []
        self.joint_limit_labels = []
        for i in range(6):
            grid.addWidget(QLabel(f"J{i + 1}"), i, 0)
            bar = QProgressBar()
            bar.setRange(0, 1000)
            bar.setTextVisible(False)
            grid.addWidget(bar, i, 1)
            lbl = QLabel("— °")
            lbl.setFont(QFont("Monospace", 9))
            lbl.setMinimumWidth(70)
            grid.addWidget(lbl, i, 2)
            self.joint_limit_bars.append(bar)
            self.joint_limit_labels.append(lbl)

        return box

    # --- ORIENTATION TCP ---

    def _build_tcp_angles_box(self):

        box = QGroupBox("Orientation TCP — Rx, Ry, Rz (°)")
        box.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)

        layout = QVBoxLayout(box)
        grid = QGridLayout()
        self.tcp_angle_labels = []

        for i, axis in enumerate(["Rx", "Ry", "Rz"]):
            name = QLabel(axis)
            name.setStyleSheet("font-weight:bold;font-size:16px;")
            grid.addWidget(name, 0, i)
            value = QLabel("0.0°")
            value.setFont(QFont("Monospace", 16))
            grid.addWidget(value, 1, i)
            self.tcp_angle_labels.append(value)

        layout.addLayout(grid)
        row = QHBoxLayout()

        self.tare_angles_btn = QPushButton("Tarer (zéro)")
        self.tare_angles_btn.clicked.connect(self._on_tare_angles_clicked)
        row.addWidget(self.tare_angles_btn)

        self.reset_angles_tare_btn = QPushButton("Réinitialiser")
        self.reset_angles_tare_btn.clicked.connect(self._on_reset_angles_tare_clicked)
        row.addWidget(self.reset_angles_tare_btn)
        layout.addLayout(row)

        return box

    def _on_tare_angles_clicked(self):
        if self.current_pose is None:
            return
        self.tcp_reference_matrix = rotvec_to_matrix(np.array(self.current_pose[3:6]))
        self._update_tcp_angle_display()

    def _on_reset_angles_tare_clicked(self):
        self.tcp_reference_matrix = np.eye(3)
        self._update_tcp_angle_display()

    def _update_tcp_angle_display(self):
        if self.current_pose is None:
            return
        current_R = rotvec_to_matrix(np.array(self.current_pose[3:6]))

        # Orientation actuelle exprimée relativement
        # à l'orientation enregistrée lors du tare.
        R_rel = self.tcp_reference_matrix.T @ current_R
        angles = np.degrees(rotation_matrix_to_euler_xyz(R_rel))
        for label, angle in zip(self.tcp_angle_labels, angles):
            label.setText(f"{angle:+.1f}°")

    # --- COMMANDES JOG ---

    def _on_jog_pressed(self, kind, axis_index, direction):
        if self.control_mode == "position":
            self._start_hold((kind, axis_index, direction))
        else:
            self._start_velocity(kind, axis_index, direction)

    def _on_jog_released(self):
        if self.control_mode == "position":
            self._stop_hold()
        else:
            self._stop_velocity()

    def _on_mode_combo_changed(self, index):
        self._stop_hold()
        self._stop_velocity()
        self.control_mode = self.mode_combo.itemData(index)

    def _start_hold(self, action):
        self._pending_hold_action = action
        self._on_hold_tick()
        self.hold_timer.start()

    def _stop_hold(self):
        self.hold_timer.stop()
        self._pending_hold_action = None

    def _on_hold_tick(self):
        if self.busy or self._pending_hold_action is None:
            return
        kind, axis_index, direction = self._pending_hold_action
        if kind == "tcp":
            self._emit_tcp_jog(axis_index, direction)
        else:
            self._emit_joint_jog(axis_index, direction)

    # --- JOG TCP POSITION ---

    def _emit_tcp_jog(self, axis_index, direction):

        if self.current_pose is None:
            return

        pos = np.array(self.current_pose[:3])
        rv = np.array(self.current_pose[3:])
        R = rotvec_to_matrix(rv)

        if axis_index < 3:
            delta = np.zeros(3)
            delta[axis_index] = direction * STEP_M
            if self.jog_frame == "tool":
                delta = R @ delta
            new_pos = pos + delta
            new_rv = rv

        else:
            Rdelta = elementary_rotation(axis_index - 3, direction * ANGLE_STEP_RAD)
            if self.jog_frame == "tool":
                Rnew = R @ Rdelta
            else:
                Rnew = Rdelta @ R
            new_pos = pos
            new_rv = matrix_to_rotvec(Rnew)

        target = [float(v) for v in list(new_pos) + list(new_rv)]

        self.action_requested.emit(
            ("moveL", target, min(self.linear_speed_m_s, MAX_SPEED_M_S), ACCELERATION)
        )

    # -- JOG JOINT ---

    def _emit_joint_jog(self, joint_index, direction):
        if self.current_joints is None:
            return
        target = list(self.current_joints)
        target[joint_index] += direction * ANGLE_STEP_RAD
        self.action_requested.emit(
            ("moveJ", target, self.joint_speed_rad_s, ACCELERATION)
        )

    # --- JOG TCP VITESSE ---

    def _start_velocity(self, kind, axis_index, direction):
        self._active_velocity = (kind, axis_index, direction)
        if kind == "tcp":
            self._emit_tcp_velocity(axis_index, direction)
        else:
            self._emit_joint_velocity(axis_index, direction)

    def _stop_velocity(self):
        if self._active_velocity is None:
            return
        self._active_velocity = None
        self.action_requested.emit(("speedStop", None, None, None))

    def _emit_tcp_velocity(self, axis_index, direction):
        if self.current_pose is None:
            return
        R = rotvec_to_matrix(np.array(self.current_pose[3:]))
        v = np.zeros(6)
        if axis_index < 3:
            local = np.zeros(3)
            local[axis_index] = direction * min(self.linear_speed_m_s, MAX_SPEED_M_S)
            v[:3] = R @ local if self.jog_frame == "tool" else local

        else:
            local = np.zeros(3)
            local[axis_index - 3] = direction * self.joint_speed_rad_s
            v[3:] = R @ local if self.jog_frame == "tool" else local
        self.action_requested.emit(
            ("speedL", [float(x) for x in v], ACCELERATION, None)
        )

    def _emit_joint_velocity(self, joint_index, direction):
        v = [0.0] * 6
        v[joint_index] = direction * self.joint_speed_rad_s
        self.action_requested.emit(("speedJ", v, ACCELERATION, None))

    def _emit_GoTo_command(self):
        pose = [
            self.spin_boxes[axis].value() for axis in ["X", "Y", "Z", "RX", "RY", "RZ"]
        ]
        # Vous calculez les joints correspondants de manière explicite
        self.action_requested.emit(
            ("IKmoveJ", pose, self.joint_speed_rad_s, ACCELERATION)
        )
        # self.request_ik.emit(pose)

    def fill_from_pose(self, pose):
        for axis, value in zip(["X", "Y", "Z", "RX", "RY", "RZ"], pose):
            self.spin_boxes[axis].setValue(value)

    def set_busy(self, busy):
        self.busy = busy

    def _on_linear_speed_changed(self, value):
        self.linear_speed_m_s = value / 1000
        self.linear_speed_label.setText(f"{value} mm/s")

    def _on_joint_speed_changed(self, value):
        self.joint_speed_rad_s = float(np.radians(value))
        self.joint_speed_label.setText(f"{value} °/s")

    def _on_frame_combo_changed(self, index):
        self.jog_frame = self.frame_combo.itemData(index)

    def _on_home_clicked(self):
        self.action_requested.emit(
            ("moveJ", list(HOME_JOINTS), self.joint_speed_rad_s, ACCELERATION)
        )

    def _on_freehand_toggled(self, checked):
        self.freehand_active = checked
        self.freehand_btn.setText(
            "Désactiver le mode freehand" if checked else "Activer le mode freehand"
        )
        self.freehand_toggled.emit(checked)
        self._set_jog_buttons_enabled(not checked)

    def _on_tcp_combo_changed(self, index):
        pose = self.tcp_combo.itemData(index)
        if pose is not None:
            self.tcp_selected.emit(pose)

    # --- MISE À JOUR ÉTAT ROBOT ---

    def refresh_tcp_list(self, tcp_list):
        name = self.tcp_combo.currentText()
        self.tcp_combo.blockSignals(True)
        self.tcp_combo.clear()
        self.tcp_combo.addItem("Par défaut (bride)", [0, 0, 0, 0, 0, 0])

        for n, p in tcp_list:
            self.tcp_combo.addItem(n, p)
        index = self.tcp_combo.findText(name)
        if index >= 0:
            self.tcp_combo.setCurrentIndex(index)
        self.tcp_combo.blockSignals(False)

    def update_state(self, pose, joints):
        self.current_pose = list(pose)
        self.current_joints = list(joints)
        positions = ur5_joint_positions(joints)
        self.arm_line.setData(pos=positions)
        self.joint_points.setData(pos=positions)
        self.GoTo_point.setData(
            pos=[self.spin_boxes[axis].value() for axis in ["X", "Y", "Z"]]
        )
        self._update_joint_limits(joints)
        self._update_position(pose)
        self._update_tcp_angle_display()

    def _update_position(self, pose):
        for ch, value in zip(self.CHANNELS, pose):
            self.reading_labels[ch].setText(f"{value:.3f}")

    def _update_joint_limits(self, joints):
        for i, angle in enumerate(joints):
            lo, hi = JOINT_LIMITS_RAD[i]
            span = hi - lo

            ratio = (angle - lo) / span if span > 0 else 0.5
            ratio = min(max(ratio, 0), 1)
            self.joint_limit_bars[i].setValue(int(ratio * 1000))
            near = ratio < 0.05 or ratio > 0.95
            if near:
                style = "QProgressBar::chunk " "{ background-color:#ef5350; }"
            else:
                style = "QProgressBar::chunk " "{ background-color:#66bb6a; }"

            self.joint_limit_bars[i].setStyleSheet(style)
            self.joint_limit_labels[i].setText(f"{np.degrees(angle):6.1f}°")

    # --- ACTIVATION CONTROLES ---

    def set_controls_enabled(self, enabled):
        self.home_btn.setEnabled(enabled)
        self.freehand_btn.setEnabled(enabled)
        self.tcp_combo.setEnabled(enabled)
        self.mode_combo.setEnabled(enabled)
        self.tare_angles_btn.setEnabled(enabled)
        self.reset_angles_tare_btn.setEnabled(enabled)
        self._set_jog_buttons_enabled(enabled)

    def _set_jog_buttons_enabled(self, enabled):
        for button in (
            self.tcp_jog_buttons + self.joint_jog_buttons + self.tcp_goto_buttons
        ):
            button.setEnabled(enabled)


# --- PAGE TEACH TCP ---


class TeachTCPPage(QWidget):
    tcp_added = pyqtSignal(str, list)
    capture_requested = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)

        root = QVBoxLayout(self)

        box = QGroupBox("Nouveau TCP")
        box.setMinimumWidth(650)

        form = QFormLayout(box)

        self.name_input = QLineEdit()
        form.addRow("Nom :", self.name_input)

        self.spin_boxes = {}

        for axis in ["X", "Y", "Z", "RX", "RY", "RZ"]:
            spin = QDoubleSpinBox()
            spin.setDecimals(3)
            spin.setRange(-3.5, 3.5)
            spin.setSingleStep(0.001)
            form.addRow(f"{axis} :", spin)
            self.spin_boxes[axis] = spin

        button = QPushButton("Ajouter à la liste des TCP")
        button.clicked.connect(self._on_add_clicked)
        form.addRow(button)

        button = QPushButton("Enregistrer sous la lise des TCP")
        button.clicked.connect(self._on_enregistrer_clicked)
        form.addRow(button)

        button = QPushButton("Load TCP depuis un fichier CSV")
        button.clicked.connect(self._on_load_clicked)
        form.addRow(button)

        root.addWidget(box, alignment=Qt.AlignmentFlag.AlignHCenter)

        list_box = QGroupBox("TCP enregistrés")
        list_box.setMinimumWidth(650)
        list_layout = QVBoxLayout(list_box)

        self.tcp_list_widget = QListWidget()
        self.tcp_list_widget.setMinimumWidth(600)
        list_layout.addWidget(
            self.tcp_list_widget, alignment=Qt.AlignmentFlag.AlignHCenter
        )
        root.addWidget(list_box, alignment=Qt.AlignmentFlag.AlignHCenter)

    def _on_add_clicked(self):
        name = self.name_input.text().strip()
        if not name:
            QMessageBox.warning(
                self, "Nom manquant", "Donne un nom à ce TCP avant de l'ajouter."
            )
            return
        pose = [
            self.spin_boxes[axis].value() for axis in ["X", "Y", "Z", "RX", "RY", "RZ"]
        ]
        self.tcp_added.emit(name, pose)
        self.tcp_list_widget.addItem(f"{name} : {['%.4f' % v for v in pose]}")
        self.name_input.clear()

    def _on_enregistrer_clicked(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Enregistrer sous", "tcp_list.csv", "CSV (*.csv)"
        )
        if not path:
            return
        try:
            with open(path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["name", "X", "Y", "Z", "RX", "RY", "RZ"])
                for i in range(self.tcp_list_widget.count()):
                    name, pose_str = self.tcp_list_widget.item(i).text().split(" : ", 1)
                    pose = [float(v) for v in ast.literal_eval(pose_str)]
                    writer.writerow([name, *pose])

            QMessageBox.information(
                self, "Enregistrement réussi", f"Liste des TCP enregistrée dans {path}"
            )
        except Exception as e:
            QMessageBox.critical(
                self,
                "Erreur d'enregistrement",
                f"Impossible d'enregistrer le fichier : {e}",
            )

    def _on_load_clicked(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Charger un fichier CSV", "", "CSV (*.csv)"
        )
        if not path:
            return

        try:
            with open(path, "r", newline="", encoding="utf-8") as f:
                rows = list(csv.reader(f))

            # Ignore an optional header row.
            if rows and rows[0] and rows[0][0].strip().lower() == "name":
                rows = rows[1:]

            self.tcp_list_widget.clear()
            for row in rows:
                if len(row) != 7:
                    raise ValueError("Chaque ligne doit contenir un nom et 6 valeurs.")
                name = row[0]
                pose = [float(v) for v in row[1:]]
                self.tcp_added.emit(name, pose)
                self.tcp_list_widget.addItem(f"{name} : {['%.4f' % v for v in pose]}")

            QMessageBox.information(
                self, "Chargement réussi", f"Liste des TCP chargée depuis {path}"
            )
        except Exception as e:
            QMessageBox.critical(
                self, "Erreur de chargement", f"Impossible de charger le fichier : {e}"
            )


# --- PAGE LOAD CELL ---


class LoadcellPage(QWidget):
    connect_requested = pyqtSignal(str, int)
    record_toggled = pyqtSignal(bool, str)
    refresh_requested = pyqtSignal(float, int, int)
    tare_requested = pyqtSignal()
    tangage_requested = pyqtSignal()
    roulis_requested = pyqtSignal()
    Yaw_requested = pyqtSignal()
    calibration_request = pyqtSignal()
    calibration_parameters_requested = pyqtSignal()
    on_high_frequency_changed = pyqtSignal(bool)

    CHANNELS = ["Fx", "Fy", "Fz", "Mx", "My", "Mz"]
    UNITS = ["N", "N", "N", "Nm", "Nm", "Nm"]
    COLORS = ["#e53935", "#43a047", "#1e88e5", "#fb8c00", "#8e24aa", "#00897b"]
    TRAIL_LENGTH = 500
    speed = 0.1
    FILTER_CUTOFF_HZ = 2.0
    FILTER_ENABLED = True

    def __init__(self, parent=None):
        super().__init__(parent)
        self.sample_index = 0
        self.current_rpm = 0.0
        # filtre passe-bas
        self.filtered_values = {channel: None for channel in self.CHANNELS}
        self.last_filter_time = None

        self.history = {channel: [] for channel in self.CHANNELS}
        self.time_history = []
        root = QHBoxLayout(self)

        # --- PANNEAU GAUCHE ---
        left = QVBoxLayout()
        left_widget = QWidget()
        left_widget.setLayout(left)
        left_widget.setMaximumWidth(340)
        self.host_input = QLineEdit(LOADCELL_HOST_DEFAULT)
        self.port_input = QLineEdit(str(LOADCELL_PORT_DEFAULT))
        self.connect_btn = QPushButton("Log in")
        self.connect_btn.clicked.connect(
            lambda: self.connect_requested.emit(
                self.host_input.text().strip(), int(self.port_input.text().strip() or 0)
            )
        )
        left.addWidget(self.connect_btn)
        # self.conn_status_label = QLabel("Disconnect")
        # form.addRow(self.conn_status_label)
        # left.addWidget(box)

        # --- LECTURE LIVE ---
        box = QGroupBox("Live data")
        grid = QGridLayout(box)
        self.reading_labels = {}
        self.channel_checkboxes = {}

        for i, (channel, unit, color) in enumerate(
            zip(self.CHANNELS, self.UNITS, self.COLORS)
        ):
            # Case à cocher à gauche (colonne 0), avec le nom du canal
            cb = QCheckBox(channel)
            cb.setChecked(True)
            cb.setStyleSheet(f"QCheckBox {{ color: {color}; font-weight: bold; }}")
            cb.toggled.connect(
                lambda checked, ch=channel: self._on_channel_toggled(ch, checked)
            )
            grid.addWidget(cb, i, 0)
            self.channel_checkboxes[channel] = cb

            # Valeur (colonne 1) et unité (colonne 2)
            label = QLabel("—")
            label.setFont(QFont("Monospace", 12))
            grid.addWidget(label, i, 1)
            grid.addWidget(QLabel(unit), i, 2)

            self.reading_labels[channel] = label
        # Ligne RPM
        rpm_cb = QCheckBox("RPM")
        rpm_cb.setChecked(True)
        rpm_cb.setStyleSheet("QCheckBox { color: #00A6A6; font-weight: bold; }")
        rpm_cb.toggled.connect(lambda checked: self._on_channel_toggled("RPM", checked))
        grid.addWidget(rpm_cb, len(self.CHANNELS), 0)

        rpm_label = QLabel("—")
        rpm_label.setFont(QFont("Monospace", 12))
        grid.addWidget(rpm_label, len(self.CHANNELS), 1)
        grid.addWidget(QLabel("RPM"), len(self.CHANNELS), 2)

        self.channel_checkboxes["RPM"] = rpm_cb
        self.reading_labels["RPM"] = rpm_label

        left.addWidget(box)

        # --- GRAVITÉ + FILTRE ---
        options_layout = QHBoxLayout()
        self.frequency_checkbox = QCheckBox("High Hz measurement")
        self.frequency_checkbox.setChecked(False)
        self.frequency_checkbox.toggled.connect(self.on_high_frequency_changed.emit)
        options_layout.addWidget(self.frequency_checkbox)
        self.filter_checkbox = QCheckBox("Low-pass filter")
        self.filter_checkbox.setChecked(self.FILTER_ENABLED)
        self.filter_checkbox.toggled.connect(self._on_filter_toggled)
        options_layout.addWidget(self.filter_checkbox)
        left.addLayout(options_layout)

        self.tare_btn = QPushButton("Inertia mesure")
        self.tare_btn.clicked.connect(self.tare_requested.emit)
        self.take_calibration = QPushButton("Calibration")
        self.take_calibration.clicked.connect(self.calibration_request.emit)
        self.calibration_parameters = QPushButton("Calibration parameters")
        self.calibration_parameters.clicked.connect(
            self.calibration_parameters_requested.emit
        )
        self.tangage_btn = QPushButton("Pitch mesure")
        self.tangage_btn.clicked.connect(self.tangage_requested.emit)
        self.roulis_btn = QPushButton("Roll Mesure")
        self.roulis_btn.clicked.connect(self.roulis_requested.emit)
        self.Yaw_btn = QPushButton("Yaw Mesure")
        self.Yaw_btn.clicked.connect(self.Yaw_requested.emit)
        left.addWidget(self.take_calibration)
        left.addWidget(self.calibration_parameters)
        left.addWidget(self.tare_btn)
        left.addWidget(self.tangage_btn)
        left.addWidget(self.roulis_btn)
        left.addWidget(self.Yaw_btn)
        self.tare_btn.setEnabled(False)
        self.tangage_btn.setEnabled(False)
        self.roulis_btn.setEnabled(False)
        self.Yaw_btn.setEnabled(False)

        # --- SWEEP STEP ---
        step = QGroupBox("Sweep parameter")
        step_layout = QHBoxLayout(step)

        # Step
        step_group = QVBoxLayout()
        step_group.addWidget(QLabel("Step (°) :"))

        self.step_combo = QComboBox()
        self.step_combo.addItems(["0.5", "1", "2", "5", "10"])
        self.step_combo.setCurrentIndex(1)
        step_group.addWidget(self.step_combo)

        step_layout.addLayout(step_group)

        # Départ
        start_group = QVBoxLayout()
        start_group.addWidget(QLabel("Start (°) :"))

        self.start_combo = QComboBox()
        self.start_combo.addItems([str(i) for i in range(-20, 20)])
        self.start_combo.setCurrentIndex(0)
        start_group.addWidget(self.start_combo)

        step_layout.addLayout(start_group)

        # Fin
        stop_group = QVBoxLayout()
        stop_group.addWidget(QLabel("End (°) :"))

        self.stop_combo = QComboBox()
        self.stop_combo.addItems([str(i) for i in range(-19, 21)])
        self.stop_combo.setCurrentIndex(39)
        stop_group.addWidget(self.stop_combo)

        step_layout.addLayout(stop_group)

        # Bouton Appliquer
        button = QPushButton("Apply")
        button.clicked.connect(self._on_apply_step)
        step_layout.addWidget(button)

        left.addWidget(step)

        # --- ENREGISTREMENT ---
        box = QGroupBox("Save CSV")
        record_layout = QVBoxLayout(box)
        self.record_btn = QPushButton("Choose a file and start")
        self.record_btn.setCheckable(True)
        self.record_btn.clicked.connect(self._on_record_toggled)
        record_layout.addWidget(self.record_btn)
        self.record_status_label = QLabel("Not saved")
        self.record_status_label.setWordWrap(True)
        record_layout.addWidget(self.record_status_label)
        left.addWidget(box)
        left.addStretch()
        root.addWidget(left_widget)

        # --- GRAPHE ---
        self.plot_widget = pg.PlotWidget()
        self.plot_widget.setLabel("bottom", "Sample")
        self.plot_widget.setLabel("left", "Value")
        self.plot_widget.showGrid(x=True, y=True, alpha=0.3)
        self.plot_widget.addLegend()
        self.curves = {}

        for channel, color in zip(self.CHANNELS, self.COLORS):
            self.curves[channel] = self.plot_widget.plot(
                [], [], pen=pg.mkPen(color=color, width=2), name=channel
            )

        root.addWidget(self.plot_widget, stretch=1)
        self.set_connected(False)
        self.showMaximized()

    def _on_filter_toggled(self, checked):
        self.FILTER_ENABLED = checked
        # Réinitialise l'état du filtre pour éviter un saut à la réactivation
        self.filtered_values = {channel: None for channel in self.CHANNELS}

    def _on_channel_toggled(self, channel, checked):
        if channel == "RPM":
            return
        self.curves[channel].setVisible(checked)

    def _set_channels(self, channels_to_show):
        """Coche uniquement les canaux donnés, décoche les autres."""
        for channel, cb in self.channel_checkboxes.items():
            cb.setChecked(channel in channels_to_show)

    def _on_apply_step(self):
        STEP = float(self.step_combo.currentText().split()[0])
        START = int(self.start_combo.currentText().split()[0])
        STOP = int(self.stop_combo.currentText().split()[0])
        if START >= STOP:
            QMessageBox.critical(
                self,
                "Erreur Paramètre",
                f"La valeur de départ est plus grand ou égale à la valeur de fin",
            )
        else:
            self.refresh_requested.emit(STEP, START, STOP)

    def _on_record_toggled(self, checked):
        if checked:
            path, _ = QFileDialog.getSaveFileName(
                self, "Enregistrer sous", "loadcell.csv", "CSV (*.csv)"
            )

            if not path:
                self.record_btn.setChecked(False)
                return

            self.record_btn.setText("Arrêter l'enregistrement")
            self.record_status_label.setText(f"Enregistrement en cours")
            self.record_toggled.emit(True, path)

        else:
            self.record_btn.setText("Choisir un fichier et démarrer")
            self.record_status_label.setText("Non enregistré")
            self.record_toggled.emit(False, "")

    def set_connected(self, connected):
        self.connect_btn.setEnabled(not connected)
        self.record_btn.setEnabled(connected)
        self.take_calibration.setEnabled(connected)
        # self.conn_status_label.setText("Connecté" if connected else "Disconnected")
        # self.conn_status_label.setStyleSheet(
        #    "color:#66bb6a;font-weight:bold;" if connected else "color:#ef5350;"
        # )

    def set_connecting(self, connecting):
        self.connect_btn.setEnabled(not connecting)

    def calibration_done(self, finish):
        self.tare_btn.setEnabled(finish)
        self.tangage_btn.setEnabled(finish)
        self.roulis_btn.setEnabled(finish)
        self.Yaw_btn.setEnabled(finish)
        self.take_calibration.setEnabled(not finish)

    def update_reading(self, reading):

        # FILTRE PASSE-BAS
        if self.FILTER_ENABLED:
            reading = self.low_pass_filter(reading)

        # AFFICHAGE LIVE
        for channel, value in zip(self.CHANNELS, reading):
            self.reading_labels[channel].setText(f"{value:.3f}")

        # HISTORIQUE / GRAPHE
        self.sample_index += 1
        self.time_history.append(self.sample_index)
        self.time_history = self.time_history[-self.TRAIL_LENGTH :]

        for channel, value in zip(self.CHANNELS, reading):

            self.history[channel].append(value)
            self.history[channel] = self.history[channel][-self.TRAIL_LENGTH :]

            self.curves[channel].setData(self.time_history, self.history[channel])

    def low_pass_filter(self, reading):
        """
        Filtre passe-bas IIR du 1er ordre.
        reading : liste/tuple [Fx, Fy, Fz, Tx, Ty, Tz]
        retourne : liste filtrée
        """
        # Fréquence d'échantillonnage actuelle
        hz = 100
        if self.frequency_checkbox.isChecked():
            hz = 400
        dt = 1.0 / hz

        # Constante de temps
        rc = 1.0 / (2.0 * math.pi * self.FILTER_CUTOFF_HZ)

        # Coefficient du filtre
        alpha = dt / (rc + dt)

        filtered = []

        for channel, value in zip(self.CHANNELS, reading):

            previous = self.filtered_values[channel]

            # Premier échantillon
            if previous is None:
                filtered_value = value

            else:
                filtered_value = previous + alpha * (value - previous)

            self.filtered_values[channel] = filtered_value
            filtered.append(filtered_value)

        return filtered

    def update_rpm(self, rpm):
        self.current_rpm = rpm
        self.reading_labels["RPM"].setText(f"{rpm:.1f}")


class SuiviTrajectoire(QWidget):

    action_requested = pyqtSignal(tuple)
    index = 0

    def __init__(self, parent=None):
        super().__init__(parent)
        root = QVBoxLayout(self)
        box = QGroupBox("Suivi de trajectoire cartésienne")
        box.setMinimumWidth(650)
        form = QFormLayout(box)

        self.bouton_parcourir = QPushButton("Ouvrir un fichier CSV")
        self.bouton_parcourir.setStyleSheet("padding: 8px; font-size: 12px;")
        self.bouton_parcourir.clicked.connect(self.ouvrir_explorateur)
        form.addWidget(self.bouton_parcourir)

        self.bouton_demarrer = QPushButton("Allez au point suivant")
        self.bouton_demarrer.setStyleSheet("padding: 8px; font-size: 12px;")
        self.bouton_demarrer.setEnabled(False)  # Désactivé par défaut
        self.bouton_demarrer.clicked.connect(self.lancer_robot)
        form.addWidget(self.bouton_demarrer)

        self.bouton_ajouter = QPushButton("Ajouter le point actuel")
        self.bouton_ajouter.setStyleSheet("padding: 8px; font-size: 12px;")
        self.bouton_ajouter.setEnabled(False)
        self.bouton_ajouter.clicked.connect(self.ajouter_point)
        form.addWidget(self.bouton_ajouter)

        self.bouton_enregistrer = QPushButton(
            "Enregistrer les points dans un fichier CSV"
        )
        self.bouton_enregistrer.setStyleSheet("padding: 8px; font-size: 12px;")
        self.bouton_enregistrer.clicked.connect(self.enregistrer_points_dans_csv)
        form.addWidget(self.bouton_enregistrer)

        # Label Fichier Sélectionné
        self.label_fichier = QLabel("Aucun fichier chargé")
        self.label_fichier.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.label_fichier.setStyleSheet("color: gray; font-style: italic;")
        form.addWidget(self.label_fichier)

        # Sélecteur de fréquence
        rate_label = QLabel("vitesse de déplacement :")
        self.rate_combo = QComboBox()
        self.rate_combo.addItems(
            ["5 deg/s", "10 deg/s", "15 deg/s", "20 deg/s", "40 deg/s", "60 deg/s"]
        )
        self.rate_combo.setCurrentIndex(1)
        form.addWidget(rate_label)
        form.addWidget(self.rate_combo)
        button = QPushButton("Appliquer")
        button.clicked.connect(self._on_apply_rate)
        form.addWidget(button)

        # Tableau de visualisation des points
        self.tableau_points = QTableWidget()
        self.tableau_points.setColumnCount(6)
        self.tableau_points.setHorizontalHeaderLabels(
            ["X (m)", "Y (m)", "Z (m)", "Rx (rad)", "Ry (rad)", "Rz (rad)"]
        )
        self.tableau_points.horizontalHeader().setStretchLastSection(True)
        form.addWidget(self.tableau_points)

        root.addWidget(box, alignment=Qt.AlignmentFlag.AlignHCenter)
        self._on_apply_rate()

    def enregistrer_points_dans_csv(self):
        if not hasattr(self, "points_charges") or not self.points_charges:
            QMessageBox.warning(
                self,
                "Aucun point à enregistrer",
                "Aucun point n'a été chargé ou ajouté pour l'enregistrement.",
            )
            return

        chemin_fichier, _ = QFileDialog.getSaveFileName(
            self,
            "Enregistrer les points dans un fichier CSV",
            "",
            "Fichiers CSV (*.csv);;Tous les fichiers (*)",
        )

        if not chemin_fichier:
            return

        try:
            with open(
                chemin_fichier, mode="w", newline="", encoding="utf-8"
            ) as fichier:
                writer = csv.writer(fichier)
                writer.writerow(["X", "Y", "Z", "Rx", "Ry", "Rz"])  # En-tête
                for point in self.points_charges:
                    writer.writerow(point)

            QMessageBox.information(
                self,
                "Enregistrement réussi",
                f"Les points ont été enregistrés dans le fichier : {chemin_fichier}",
            )
        except Exception as e:
            QMessageBox.critical(
                self,
                "Erreur d'enregistrement",
                f"Impossible d'enregistrer le fichier CSV :\n{str(e)}",
            )

    def _on_apply_rate(self):
        vitesse_str = self.rate_combo.currentText()
        vitesse_deg_s = int(vitesse_str.split()[0])
        vitesse_rad_s = np.radians(vitesse_deg_s)
        self.speed = vitesse_rad_s

    def update_state(self, pose, joints):
        self.current_pose = list(pose)
        self.current_joints = list(joints)

    def ajouter_point(self):

        if self.current_pose is None:
            QMessageBox.warning(
                self,
                "Erreur",
                "La pose actuelle du robot n'est pas disponible.",
            )
            return

        # Ajouter le point actuel à la liste
        if not hasattr(self, "points_charges"):
            self.points_charges = []
        self.points_charges.append(self.current_pose)

        # Mettre à jour le tableau Qt
        self.tableau_points.setRowCount(len(self.points_charges))
        for ligne_idx, point in enumerate(self.points_charges):
            for col_idx, valeur in enumerate(point):
                item = QTableWidgetItem(f"{valeur:.4f}")
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.tableau_points.setItem(ligne_idx, col_idx, item)

    def ouvrir_explorateur(self):
        # Utilisation du QFileDialog natif de Qt
        chemin_fichier, _ = QFileDialog.getOpenFileName(
            self,
            "Sélectionnez le fichier de trajectoire CSV",
            "",
            "Fichiers CSV (*.csv);;Tous les fichiers (*)",
        )

        if not chemin_fichier:
            return

        nom_fichier = chemin_fichier.split("/")[-1]
        self.label_fichier.setText(f"Fichier : {nom_fichier}")
        self.points_charges = []  # Reset
        try:
            with open(chemin_fichier, mode="r", encoding="utf-8") as fichier:
                lecteur_csv = csv.reader(fichier)
                next(lecteur_csv, None)  # Ignorer l'en-tête (X, Y, Z...)

                for ligne in lecteur_csv:
                    if len(ligne) == 6:
                        self.points_charges.append([float(valeur) for valeur in ligne])

            if not self.points_charges:
                QMessageBox.warning(
                    self,
                    "Attention",
                    "Le fichier CSV ne contient aucune donnée valide.",
                )
                self.bouton_demarrer.setEnabled(False)
                return

            # Remplissage du tableau Qt (QTableWidget)
            self.tableau_points.setRowCount(len(self.points_charges))
            for ligne_idx, point in enumerate(self.points_charges):
                for col_idx, valeur in enumerate(point):
                    item = QTableWidgetItem(f"{valeur:.4f}")
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                    self.tableau_points.setItem(ligne_idx, col_idx, item)

        except Exception as e:
            QMessageBox.critical(
                self,
                "Erreur de lecture",
                f"Impossible de lire le fichier CSV :\n{str(e)}",
            )
            self.bouton_demarrer.setEnabled(False)

    def lancer_robot(self):

        self.tableau_points.setRowCount(len(self.points_charges))
        point = self.points_charges[self.index]
        speed = self.speed
        if len(point) != 6:
            QMessageBox.critical(
                self,
                "Erreur de lecture",
                f"le point à la ligne {self.index + 1} ne contient pas 6 valeurs.",
            )

        # Colorer la ligne actuelle en orange
        self.colorer_ligne(self.index, "#FFE100F6")

        pose = [f"{valeur:.4f}" for valeur in point]
        pose = [float(x) for x in pose]
        self.action_requested.emit(("IKmoveJ", pose, speed, ACCELERATION))
        self.index = self.index + 1
        if self.index >= len(self.points_charges):
            QMessageBox.information(
                self, "Fin de trajectoire", "Tous les points ont été exécutés."
            )
            self.index = 0  # Reset pour la prochaine exécution
            for colonne in range(self.tableau_points.columnCount()):
                for ligne in range(self.tableau_points.rowCount()):
                    item = self.tableau_points.item(ligne, colonne)
                    if item is not None:
                        item.setBackground(QColor("white"))

    def colorer_ligne(self, ligne, couleur):
        for colonne in range(self.tableau_points.columnCount()):
            item = self.tableau_points.item(ligne, colonne)
            old_item = self.tableau_points.item(self.index - 1, colonne)
            if old_item is not None:
                old_item.setBackground(QColor("white"))
            if item is not None:
                item.setBackground(QColor(couleur))


class PageAnalyse(QWidget):

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Analyse de données")
        self.resize(600, 500)
        self.thread_actif = None

        # --- Sélection du fichier ---
        self.champ_fichier = QLineEdit()
        self.champ_fichier.setReadOnly(True)
        self.champ_fichier.setPlaceholderText("Aucun fichier CSV sélectionné")

        self.bouton_parcourir = QPushButton("Parcourir…")
        self.bouton_parcourir.clicked.connect(self.choisir_fichier)

        ligne_fichier = QHBoxLayout()
        ligne_fichier.addWidget(QLabel("Fichier CSV :"))
        ligne_fichier.addWidget(self.champ_fichier, stretch=1)
        ligne_fichier.addWidget(self.bouton_parcourir)

        # --- Paramètres (variables globales) ---
        self.champs_param = {
            "V_VENT": QLineEdit(str(V_VENT)),
            "RHO": QLineEdit(str(RHO)),
            "S_REF": QLineEdit(str(S_REF)),
            "C_REF": QLineEdit(str(C_REF)),
            "B_REF": QLineEdit(str(B_REF)),
        }
        libelles = {
            "V_VENT": "Vitesse du vent V_VENT (m/s)",
            "RHO": "Masse volumique RHO (kg/m³)",
            "S_REF": "Surface alaire S_REF (m²)",
            "C_REF": "Corde moyenne C_REF (m)",
            "B_REF": "Envergure B_REF (m)",
        }
        form = QFormLayout()
        for nom, champ in self.champs_param.items():
            form.addRow(libelles[nom], champ)

        self.bouton_confirmer = QPushButton("Confirmer")
        self.bouton_confirmer.clicked.connect(self.confirmer_parametres)

        boite_param = QGroupBox("Paramètres soufflerie et avion")
        layout_param = QVBoxLayout(boite_param)
        layout_param.addLayout(form)
        layout_param.addWidget(self.bouton_confirmer)

        # --- Boutons d'analyse ---
        self.bouton_inertie = QPushButton("Analyse d'inertie")
        self.bouton_inertie.clicked.connect(
            lambda: self.lancer_analyse(analyse_inertie, "Analyse d'inertie")
        )

        self.bouton_aero = QPushButton("Mesures aérodynamiques")
        self.bouton_aero.clicked.connect(
            lambda: self.lancer_analyse(analyse_aero, "Analyse aérodynamique")
        )

        self.bouton_loadcell = QPushButton("Mesures loadcell")
        self.bouton_loadcell.clicked.connect(
            lambda: self.lancer_analyse(analyse_loadcell, "Analyse mesure loadcell")
        )

        ligne_boutons = QHBoxLayout()
        ligne_boutons.addWidget(self.bouton_inertie)
        ligne_boutons.addWidget(self.bouton_aero)
        ligne_boutons.addWidget(self.bouton_loadcell)

        # --- Journal ---
        self.journal = QTextEdit()
        self.journal.setReadOnly(True)

        # --- Layout principal ---
        layout = QVBoxLayout(self)
        layout.addLayout(ligne_fichier)
        layout.addWidget(boite_param)
        layout.addLayout(ligne_boutons)
        layout.addWidget(QLabel("Journal :"))
        layout.addWidget(self.journal)

        self.maj_etat_boutons()

    # ------------------------------------------------------------------
    def confirmer_parametres(self):
        """Valide les champs puis met à jour les variables globales du fichier."""
        global V_VENT, RHO, S_REF, C_REF, B_REF

        valeurs = {}
        for nom, champ in self.champs_param.items():
            texte = champ.text().strip().replace(",", ".")  # accepte la virgule
            try:
                valeur = float(texte)
            except ValueError:
                QMessageBox.warning(
                    self,
                    "Valeur invalide",
                    f"« {champ.text()} » n'est pas un nombre valide pour {nom}.",
                )
                return
            if valeur <= 0:
                QMessageBox.warning(
                    self, "Valeur invalide", f"{nom} doit être strictement positif."
                )
                return
            valeurs[nom] = valeur

        # Tout est valide : on applique aux globales
        V_VENT = valeurs["V_VENT"]
        RHO = valeurs["RHO"]
        S_REF = valeurs["S_REF"]
        C_REF = valeurs["C_REF"]
        B_REF = valeurs["B_REF"]

        self.journal.append(
            "Paramètres mis à jour : "
            + ", ".join(f"{k} = {v}" for k, v in valeurs.items())
        )

    def choisir_fichier(self):
        chemin, _ = QFileDialog.getOpenFileName(
            self,
            "Choisir un fichier CSV",
            "",
            "Fichiers CSV (*.csv);;Tous les fichiers (*)",
        )
        if chemin:
            self.champ_fichier.setText(chemin)
            self.journal.append(f"Fichier sélectionné : {chemin}")
            self.maj_etat_boutons()

    def maj_etat_boutons(self):
        """Active les boutons seulement si un fichier est choisi et qu'aucun calcul n'est en cours."""
        libre = self.thread_actif is None
        pret = bool(self.champ_fichier.text()) and libre
        self.bouton_inertie.setEnabled(pret)
        self.bouton_aero.setEnabled(pret)
        self.bouton_parcourir.setEnabled(libre)
        self.bouton_confirmer.setEnabled(libre)  # pas de changement pendant un calcul

    def lancer_analyse(self, fonction, nom: str):
        chemin = self.champ_fichier.text()
        if not chemin or not Path(chemin).is_file():
            QMessageBox.warning(
                self, "Fichier manquant", "Choisis d'abord un fichier CSV valide."
            )
            return

        self.journal.append(f"{nom} en cours…")
        self.thread_actif = AnalyseThread(fonction, chemin, nom, self)
        self.thread_actif.termine.connect(self.sur_succes)
        self.thread_actif.erreur.connect(self.sur_erreur)
        self.thread_actif.finished.connect(self.sur_fin_thread)
        self.thread_actif.start()
        self.maj_etat_boutons()

    def sur_succes(self, message: str):
        self.journal.append(message)

    def sur_erreur(self, trace: str):
        self.journal.append(f"Erreur :\n{trace}")
        QMessageBox.critical(self, "Erreur", "Le traitement a échoué. Voir le journal.")

    def sur_fin_thread(self):
        self.thread_actif.deleteLater()
        self.thread_actif = None
        self.maj_etat_boutons()

    def closeEvent(self, event):
        # Évite de fermer la fenêtre pendant qu'un thread tourne
        if self.thread_actif is not None and self.thread_actif.isRunning():
            self.thread_actif.wait()
        event.accept()


# --- FENÊTRE PRINCIPALE ---


class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Contrôle UR5")

        # --- VARIABLES ROBOT ---
        self.rtde_c = None
        self.robot_ip = ""
        self.connect_worker = None
        self.receive_worker = None
        self.action_worker = None
        self.tcp_list = []
        self.pose = [0, 0, 0, 0, 0, 0]
        self.speed = [0, 0, 0, 0, 0, 0]
        self.joints = [0, 0, 0, 0, 0, 0]
        self.connection_lost = False

        # Vérification légère de l'état de connexion
        self.health_timer = QTimer(self)
        self.health_timer.setInterval(200)
        self.health_timer.timeout.connect(self._check_connection_health)

        self.rtde_lock = threading.Lock()

        # --- VARIABLES LOAD CELL ---
        self.loadcell_worker = None
        self.csv_file = None
        self.csv_writer = None
        self.recording = False
        self.loadcell_tare = [0] * 6
        self.last_raw_loadcell_reading = None
        self.first_tare = True
        self.high_frequency = False
        self.b_f, self.w, self.b_t, self.r = 0, 0, 0, 0
        self.b_f_2, self.w_2, self.b_t_2, self.r_2 = 0, 0, 0, 0
        self.calibration_a_vide_faite = False
        self.last_perf_counter = 0
        self.r_cg_tcp = np.zeros(3)
        self.cog_measured = None  # np.array([x, y, z]) en m, à remplir quand ton identification se termine

        # --- LAYOUT ---
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # --- HEADER ---
        self.header = HeaderBar()
        self.header.reconnect_requested.connect(self._on_reconnect_requested)
        root.addWidget(self.header)

        # --- NAVIGATION ---
        nav = QHBoxLayout()
        nav.setContentsMargins(8, 6, 8, 6)
        self.nav_buttons = {}

        for name in [
            "Connexion",
            "Jog",
            "Loadcell",
            "Teach TCP",
            "Trajectory",
            "Processing",
        ]:
            button = QPushButton(name)
            button.clicked.connect(lambda _, n=name: self._go_to_page(n))
            nav.addWidget(button)
            self.nav_buttons[name] = button

        nav.addStretch()
        nav_widget = QWidget()
        nav_widget.setLayout(nav)
        root.addWidget(nav_widget)

        # --- PAGES ---

        self.stack = QStackedWidget()
        self.connection_page = ConnectionPage()
        self.jog_page = JogPage()
        self.loadcell_page = LoadcellPage()
        self.teach_page = TeachTCPPage()
        self.suivi_trajectoire = SuiviTrajectoire()
        self.Analyse = PageAnalyse()
        self.calib_settings = CalibrationSettings()

        for page in [
            self.connection_page,
            self.jog_page,
            self.loadcell_page,
            self.teach_page,
            self.suivi_trajectoire,
            self.Analyse,
        ]:
            self.stack.addWidget(page)
        root.addWidget(self.stack)
        self.setStatusBar(QStatusBar())

        # --- GUI LOADCELL ---
        self._latest_tared = None
        self.gui_timer = QTimer(self)
        self.gui_timer.setInterval(80)  # 25 Hz
        self.gui_timer.timeout.connect(self._refresh_gui)
        self.gui_timer.start()

        # --- Update Interface Robot Data ---
        self.interface_timer = QTimer(self)
        self.interface_timer.setInterval(40)  # 25 Hz
        self.interface_timer.timeout.connect(self._on_update_interface)
        self.interface_timer.start()

        # --- SIGNALS ---

        self.connection_page.connect_requested.connect(self._on_connect_requested)
        self.jog_page.action_requested.connect(self._on_action_requested)
        self.jog_page.freehand_toggled.connect(self._on_freehand_toggled)
        self.jog_page.tcp_selected.connect(self._on_tcp_selected)
        self.jog_page.capture_requested.connect(self._on_capture_requested)
        self.teach_page.tcp_added.connect(self._on_tcp_added)
        self.teach_page.capture_requested.connect(self._on_capture_requested)
        self.loadcell_page.connect_requested.connect(
            self._on_loadcell_connect_requested
        )
        self.loadcell_page.record_toggled.connect(self._on_loadcell_record_toggled)
        self.loadcell_page.refresh_requested.connect(
            self._on_loadcell_refresh_requested
        )
        self.loadcell_page.tare_requested.connect(self._on_inertia_requested)
        self.loadcell_page.tangage_requested.connect(self._on_tangage_requested)
        self.loadcell_page.roulis_requested.connect(self._on_roulis_requested)
        self.loadcell_page.Yaw_requested.connect(self._on_Yaw_requested)
        self.loadcell_page.calibration_request.connect(self._on_calibration_requested)
        self.loadcell_page.calibration_parameters_requested.connect(
            self._on_calibration_parameters_requested
        )
        self.loadcell_page.on_high_frequency_changed.connect(
            self._on_high_frequency_changed
        )
        self.suivi_trajectoire.action_requested.connect(self._on_action_requested)

        self._go_to_page("Connexion")

    # --- NAVIGATION ---

    def _go_to_page(self, name):
        indexes = {
            "Connexion": 0,
            "Jog": 1,
            "Loadcell": 2,
            "Teach TCP": 3,
            "Trajectory": 4,
            "Processing": 5,
        }
        self.stack.setCurrentIndex(indexes[name])
        self.header.set_title(name)

    # --- CONNEXION ROBOT ---

    def _on_connect_requested(self, ip):
        self.robot_ip = ip
        self.connection_page.set_connecting(True)
        self.connection_page.set_status(f"Connexion à {ip}...")

        if self.connect_worker and self.connect_worker.isRunning():
            self.connect_worker.stop()

        if self.receive_worker and self.receive_worker.isRunning():
            self.receive_worker.stop()

        self.connect_worker = ConnectWorker(ip, self.rtde_lock)
        self.connect_worker.connected_ok.connect(self._on_connected_ok)
        self.connect_worker.connection_failed.connect(self._on_connection_failed)
        self.connect_worker.connection_lost.connect(self._on_connection_lost)
        self.connect_worker.start()

    def _on_connected_ok(self, rtde_c):
        self.rtde_c = rtde_c
        self.header.set_connected(True, self.robot_ip)
        self.connection_page.set_connecting(False)
        self.connection_page.set_status("Connecté.")
        self.connection_lost = False
        self._set_robot_ui_locked(False)
        # le mode freehand ne peut pas être resté actif après une coupure
        self.jog_page.freehand_active = False
        self.jog_page.freehand_btn.setChecked(False)
        self.jog_page.freehand_btn.setText("Activer le mode freehand")
        # --- DÉMARRAGE DU THREAD DE LECTURE RTDE ---

        if self.receive_worker and self.receive_worker.isRunning():
            self.receive_worker.stop()
        self.receive_worker = RTDEReceiveWorker(self.robot_ip)
        self.receive_worker.data_updated.connect(self._on_rtde_data)
        self.receive_worker.connection_lost.connect(self._on_connection_lost)
        self.receive_worker.connection_failed.connect(self._on_connection_failed)
        self.receive_worker.rpm_updated.connect(self.loadcell_page.update_rpm)
        self.receive_worker.start()
        self.health_timer.start()
        self._go_to_page("Jog")

    def _on_rtde_data(self, pose, joints, speed, rpm):
        self.pose = pose
        self.speed = speed
        self.joints = joints
        self.current_rpm = rpm
        # self._check_velocity_safety(joints)

    def _on_update_interface(self):
        if self.stack.currentWidget() == self.jog_page:
            self.jog_page.update_state(self.pose, self.joints)
        if self.stack.currentWidget() == self.suivi_trajectoire:
            self.suivi_trajectoire.update_state(self.pose, self.joints)

    def _on_connection_failed(self, message):
        self.connection_page.set_connecting(False)
        self.connection_page.set_status("Échec de connexion.")
        if self.connection_lost:
            self.header.set_connection_lost(self.robot_ip)
        else:
            self.header.set_connected(False)
        QMessageBox.critical(self, "Connexion", message)

    def _on_connection_lost(self, message=""):
        self._handle_connection_lost(message)

    # --- LOAD CELL ---

    def _on_loadcell_connect_requested(self, host, port):
        if not host or not port:
            QMessageBox.warning(self, "Loadcell", "Host et port requis.")
            return

        if self.loadcell_worker and self.loadcell_worker.isRunning():
            self.loadcell_worker.stop_polling()
        self.loadcell_page.set_connecting(True)
        self.loadcell_worker = LoadcellWorker(host, port)
        self.loadcell_worker.connected_ok.connect(self._on_loadcell_connected_ok)
        self.loadcell_worker.connection_failed.connect(
            self._on_loadcell_connection_failed
        )
        self.loadcell_worker.reading_updated.connect(self._on_loadcell_reading)

        self.loadcell_worker.start()

    def _on_loadcell_connected_ok(self):
        self.loadcell_page.set_connected(True)
        self.statusBar().showMessage("Loadcell connectée")

    def _on_loadcell_connection_failed(self, message):
        self.loadcell_page.set_connecting(False)
        self.loadcell_page.set_connected(False)
        self.statusBar().showMessage("Loadcell déconnectée")
        QMessageBox.warning(self, "Loadcell", message)

    def _on_loadcell_calibrated(self):
        self.cog_measured = np.asarray(self.r_2, float).copy()  # repère loadcell, en m
        QMessageBox.warning(self, "LoadCell", "Calibration à terminée avec succès!!!")
        self.loadcell_page.calibration_done(True)
        centre_masse_objet = R_LC_TO_TCP @ self.r_2
        self.r_cg_tcp = R_LC_TO_TCP @ self.r_2
        centre_masse_objet[2] += 0.037  # 37 mm en mètres
        centre_masse_objet = centre_masse_objet
        centre_masse_objet = np.concatenate([centre_masse_objet, [0, 0, 0]])
        centre_masse_objet_mm = centre_masse_objet * 1000
        QMessageBox.warning(
            self,
            "LoadCell",
            f"Le centre de masse calculé est : X = {centre_masse_objet_mm[0]} Y = {centre_masse_objet_mm[1]} Z = {centre_masse_objet_mm[2]},",
        )
        self._on_tcp_added("centre masse objet", centre_masse_objet)
        self._on_tcp_selected(centre_masse_objet)
        self._on_loadcell_tare_requested()
        return

    def _on_loadcell_refresh_requested(self, STEP, START, STOP):
        global AERO_STEP, AERO_START, AERO_STOP
        AERO_STEP = STEP
        AERO_START = START
        AERO_STOP = STOP

    def _on_high_frequency_changed(self, state):
        self.high_frequency = state

    def _on_loadcell_reading(self, reading):
        self.last_raw_loadcell_reading = reading

        # Lecture brute si aucune tare active ou si la pose du robot n'est pas encore connue
        if self.pose is None or not any(self.loadcell_tare):
            tared = tuple(reading)
        else:
            tared = self._compensate(reading)

        tared = tuple(self.calib_settings.add_offsets(tared))

        self._latest_tared = tared

        # Enregistrement
        if self.recording and self.csv_writer is not None:

            now = time.perf_counter_ns()

            if not self.high_frequency:
                # Enregistrement à 100 Hz maximum
                if now - self.last_perf_counter >= 10_000_000:
                    self.csv_writer.writerow(
                        [now, *tared, *self.pose, *self.speed, self.current_rpm]
                    )
                    self.last_perf_counter = now

            else:
                # Enregistrement à la fréquence maximale
                self.csv_writer.writerow(
                    [now, *tared, *self.pose, *self.speed, self.current_rpm]
                )
                self.last_perf_counter = now

    def _refresh_gui(self):
        if self._latest_tared is not None:
            self.loadcell_page.update_reading(self._latest_tared)

    def _compensate(self, reading):
        reading = np.asarray(reading, dtype=float)

        # reading = self.loadcell_page.low_pass_filter(reading)
        Rlc = R_LC_TO_TCP  # loadcell -> TCP
        R_bt = R.from_rotvec(self.pose[3:6]).as_matrix()  # TCP -> base
        r_ref = self.calib_settings.reference_point_tcp(self.cog_measured, Rlc, R_bt)

        # 1) loadcell -> TCP : lecture brute
        F = Rlc @ reading[:3]
        M = Rlc @ reading[3:6]

        # Gravité exprimée dans le TCP (w est dans le repère base)
        g1 = R_bt.T @ self.w
        g2 = R_bt.T @ self.w_2

        # 2) Étape 1 : calibration à vide (paramètres estimés en repère loadcell -> passés en TCP)
        F = F - Rlc @ self.b_f - g1
        M = M - Rlc @ self.b_t - np.cross(Rlc @ self.r, g1)

        # 3) Étape 2 : calibration avec l'objet
        F = F - Rlc @ self.b_f_2 - g2
        M = M - Rlc @ self.b_t_2 - np.cross(Rlc @ self.r_2, g2)
        M = M - np.cross(r_ref, F)

        # 4) TCP -> base
        F_world = R_bt @ F
        M_world = R_bt @ M
        return tuple(np.concatenate([F_world, M_world]))

    def rotation_entre_tcp(self, tcp1, tcp2):

        R1 = R.from_rotvec(tcp1)
        R2 = R.from_rotvec(tcp2)

        R_relative = R2.inv() * R1

        return R_relative.as_matrix()

    def _on_loadcell_tare_requested(self):
        if self.last_raw_loadcell_reading is not None:
            self.loadcell_tare = list(self.last_raw_loadcell_reading)
            self.statusBar().showMessage("Loadcell tarée")

    def _on_calibration_requested(self):
        calib = getattr(self, "calib", None)
        if calib is not None and calib.isRunning():
            return
        QMessageBox.warning(
            self, "LoadCell", "Démarrage de la calibration. Le robot va bouger!"
        )
        self.calibration_a_vide_faite = False
        self.calib = LoadcellTare(self.rtde_c, self.rtde_lock, parent=self)
        self.loadcell_worker.reading_updated.connect(self.calib.on_reading)
        self.receive_worker.data_updated.connect(self.calib.on_tcp)
        self.calib.Calibration_Data.connect(self._on_calibration_data)
        self.calib.start()

    def _on_calibration_parameters_requested(self):
        R_bt = R.from_rotvec(self.pose[3:6]).as_matrix()
        dlg = CalibrationParametersDialog(
            self.calib_settings,
            self.cog_measured,
            R_base_from_lc=R_bt @ R_LC_TO_TCP,
            parent=self,
        )
        dlg.settings_applied.connect(self._set_calib_settings)
        dlg.exec()

    def _set_calib_settings(self, settings):
        self.calib_settings = settings

    def _on_inertia_requested(self):
        QMessageBox.warning(
            self, "LoadCell", "Démarrage de la séquence de mesure d'inertie"
        )
        vitesse, ok = QInputDialog.getDouble(
            self,
            "Vitesse cible",
            "Entrez la vitesse cible (rad/s) :",
            1,  # Valeur par défaut
            0.1,  # Valeur minimale
            3.0,  # Valeur maximale
            2,  # Nombre de décimales
        )
        if not ok:
            return
        acceleration, ok = QInputDialog.getDouble(
            self,
            "Accélération cible",
            "Entrez l'accélération' cible (rad/s2) :",
            1,  # Valeur par défaut
            0.1,  # Valeur minimale
            3.0,  # Valeur maximale
            2,  # Nombre de décimales
        )
        if not ok:
            return
        self.vitesse_cible = vitesse
        self.acceleration_cible = acceleration

        QMessageBox.warning(self, "LoadCell", "Le robot va bouger à haut vitesse!!!")

        self.inertia = InertiaMesure(
            self.rtde_c,
            self.rtde_lock,
            self.vitesse_cible,
            self.acceleration_cible,
            parent=self,
        )
        self.receive_worker.data_updated.connect(self.inertia.on_tcp)
        self.inertia.inertia_done.connect(self._on_inertia_done)
        self.inertia.start()

    def _on_inertia_done(self):
        QMessageBox.warning(self, "LoadCell", "Fin de la séquence de mesure d'inertie")

    def _on_tangage_requested(self):
        QMessageBox.warning(
            self,
            "LoadCell",
            "Démarrage de la séquence de mesure aérodynamique entre +-20 deg de tangage selon le step spécifié",
        )
        QMessageBox.warning(self, "LoadCell", "Le robot va bouger!!!!")
        self.type = 1
        self.aero = AeroMesure(self.type, self.rtde_c, self.rtde_lock, parent=self)
        self.aero.Mesure_aero_done.connect(self._Mesure_Aero_Done)
        self.receive_worker.data_updated.connect(self.aero.on_tcp)
        self.aero.start()

    def _on_roulis_requested(self):
        QMessageBox.warning(
            self,
            "LoadCell",
            "Démarrage de la séquence de mesure aérodynamique entre +-20 deg de roulis selon le step spécifié",
        )
        QMessageBox.warning(self, "LoadCell", "Le robot va bouger!!!!")
        self.type = 2
        self.aero = AeroMesure(self.type, self.rtde_c, self.rtde_lock, parent=self)
        self.aero.Mesure_aero_done.connect(self._Mesure_Aero_Done)
        self.receive_worker.data_updated.connect(self.aero.on_tcp)
        self.aero.start()

    def _on_Yaw_requested(self):
        QMessageBox.warning(
            self,
            "LoadCell",
            "Démarrage de la séquence de mesure aérodynamique entre +-20 deg de lacet selon le step spécifié",
        )
        QMessageBox.warning(self, "LoadCell", "Le robot va bouger!!!!")
        self.type = 3
        self.aero = AeroMesure(self.type, self.rtde_c, self.rtde_lock, parent=self)
        self.aero.Mesure_aero_done.connect(self._Mesure_Aero_Done)
        self.receive_worker.data_updated.connect(self.aero.on_tcp)
        self.aero.start()

    def _Mesure_Aero_Done(self):
        QMessageBox.warning(
            self,
            "LoadCell",
            "Fin de la mesure",
        )

    def _on_calibration_data(self, b_f, w, b_t, r):
        if not self.calibration_a_vide_faite:
            self.b_f, self.w, self.b_t, self.r = b_f, w, b_t, r
            self.calibration_a_vide_faite = True
            QMessageBox.warning(
                self,
                "LoadCell",
                "Calibration à vide terminée. Ajoutez l'objet, puis OK.",
            )
            QMessageBox.warning(self, "LoadCell", "Attention, le robot va bouger")
            self.calib.wait()
            self.calib.second_pass = True
            self.calib.start()
        else:
            self.b_f_2, self.w_2, self.b_t_2, self.r_2 = b_f, w, b_t, r
            self._on_loadcell_calibrated()

    def _on_loadcell_record_toggled(self, enabled, path):
        if enabled:
            try:
                self.csv_file = open(path, "w", newline="")

            except Exception as e:
                QMessageBox.warning(
                    self, "Enregistrement CSV", f"Impossible d'ouvrir le fichier : {e}"
                )
                self.loadcell_page.record_btn.setChecked(False)
                return
            self.csv_writer = csv.writer(self.csv_file)
            self.csv_writer.writerow(
                [
                    "timestamp",
                    *LoadcellPage.CHANNELS,
                    "X",
                    "Y",
                    "Z",
                    "Rx",
                    "Ry",
                    "Rz",
                    "Vx",
                    "Vy",
                    "Vz",
                    "Vrx",
                    "Vry",
                    "Vrz",
                    "RPM",
                ]
            )
            self.recording = True

        else:
            self.recording = False
            if self.csv_file:
                self.csv_file.close()
            self.csv_file = None
            self.csv_writer = None

    # --- SURVEILLANCE CONNEXION ---

    def _check_connection_health(self):
        if self.rtde_c is None:
            return True
        try:
            connected = self.rtde_c.isConnected()
        except Exception:
            connected = True
        program_running = True

        try:
            program_running = bool(self.rtde_c.getRobotStatus() & 0b0010)

        except Exception:
            try:
                program_running = self.rtde_c.isProgramRunning()
            except Exception:
                program_running = True

        if not connected or not program_running:
            self.jog_page._active_velocity = None
            self._handle_connection_lost()
            return False

        return True

    # --- SÉCURITÉ JOINTS ---

    def _check_velocity_safety(self, joints):
        if (
            self.jog_page.control_mode != "velocity"
            or self.jog_page._active_velocity is None
        ):
            return

        for angle, (lo, hi) in zip(joints, JOINT_LIMITS_RAD):
            span = hi - lo
            ratio = (angle - lo) / span if span > 0 else 0.5
            if ratio < 0.02 or ratio > 0.98:
                self.jog_page._active_velocity = None
                if self.rtde_c:
                    self.action_worker = ActionWorker(lambda: self.rtde_c.speedStop())
                    self.action_worker.start()

                self.statusBar().showMessage(
                    "Vitesse coupée automatiquement : " "limite de joint approchée"
                )
                break

    def _handle_connection_lost(self, reason=""):
        if self.connection_lost:  # évite les appels multiples (receive, health, action)
            return
        self.connection_lost = True
        self.health_timer.stop()

        # 1) Arrêter les séquences en cours (aéro, inertie, calibration)
        for name in ("aero", "inertia", "calib"):
            t = getattr(self, name, None)
            if t is not None and t.isRunning():
                t.requestInterruption()
                t.wait(2000)

        # 2) Arrêter l'enregistrement CSV en cours
        if self.recording:
            self.loadcell_page.record_btn.setChecked(False)
            self.loadcell_page._on_record_toggled(False)

        # 3) Arrêter les workers RTDE et fermer l'interface de contrôle
        if self.connect_worker and self.connect_worker.isRunning():
            self.connect_worker.stop()
        if self.receive_worker and self.receive_worker.isRunning():
            self.receive_worker.stop()
        if self.rtde_c is not None:
            try:
                self.rtde_c.disconnect()
            except Exception:
                pass
            self.rtde_c = None  # _on_action_requested ignore alors toute commande

        # 4) Verrouiller l'UI et forcer le retour à la page Connexion
        self._set_robot_ui_locked(True)
        self.header.set_connection_lost(self.robot_ip)
        self.connection_page.set_connecting(False)
        self.connection_page.set_status(
            "Connexion perdue. Relance External Control sur le pendant, "
            "puis clique sur « Se connecter »."
        )
        self.statusBar().showMessage("Connexion perdue — reconnexion requise")
        self._go_to_page("Connexion")
        QMessageBox.warning(
            self,
            "Connexion perdue",
            "La connexion avec le robot est perdue.\n"
            "Tu dois te reconnecter pour continuer.",
        )

    def _set_robot_ui_locked(self, locked):
        for name, btn in self.nav_buttons.items():
            if name != "Connexion":
                btn.setEnabled(not locked)
        self.jog_page.set_controls_enabled(not locked)
        self.suivi_trajectoire.bouton_demarrer.setEnabled(not locked)
        self.suivi_trajectoire.bouton_ajouter.setEnabled(not locked)
        self.loadcell_page.setEnabled(not locked)

    # --- RECONNEXION ---

    def _on_reconnect_requested(self):
        if self.robot_ip:
            self._on_connect_requested(self.robot_ip)

    # --- COMMANDES ROBOT ---

    def _on_action_requested(self, action):
        if self.rtde_c is None:
            return
        kind = action[0]

        if kind == "moveL":
            _, target, speed, accel = action
            if not self._check_pose_safe(target):
                return
            fn = lambda: self.rtde_c.moveL(target, speed, accel, True)

        elif kind == "moveJ":
            _, target, speed, accel = action
            if not self._check_joints_safe(target):
                return
            fn = lambda: self.rtde_c.moveJ(target, speed, accel, True)

        elif kind == "speedL":
            _, velocity, accel, _ = action
            fn = lambda: self.rtde_c.speedL(velocity, accel, True)

        elif kind == "speedJ":
            _, velocity, accel, _ = action
            fn = lambda: self.rtde_c.speedJ(velocity, accel, True)

        elif kind == "speedStop":
            fn = lambda: self.rtde_c.speedStop(DECCELERATION)

        elif kind == "IKmoveJ":
            _, pose, speed, accel = action
            with self.rtde_lock:
                joints = self.rtde_c.getInverseKinematics(pose)
            if not joints:
                QMessageBox.warning(
                    self,
                    "Mouvement IK",
                    "Aucune solution IK disponible pour cette pose.",
                )
                return
            if not self._check_joints_safe(joints):
                return
            print(f"IK solution: {joints}")
            fn = lambda: self.rtde_c.moveJ(joints, speed, accel, True)

        else:
            return

        self.jog_page.set_busy(True)
        self.statusBar().showMessage("Déplacement en cours...")
        self.action_worker = ActionWorker(
            fn,
            self.rtde_c,
            self.rtde_lock,
            wait_async=kind in ("moveL", "moveJ", "IKmoveJ"),
        )
        self.action_worker.finished_ok.connect(self._on_action_finished)
        self.action_worker.failed.connect(self._on_action_failed)
        self.action_worker.start()

    # --- VÉRIFICATIONS SÉCURITÉ ---

    def _check_pose_safe(self, pose):
        try:
            with self.rtde_lock:
                safe = self.rtde_c.isPoseWithinSafetyLimits(pose)
        except Exception as e:
            print(f"Vérification de pose impossible : {e}")
            safe = False  # dans le doute, on ne bouge pas
        if not safe:
            self.jog_page.set_busy(False)
            self.statusBar().showMessage("Mouvement refusé : pose non sécuritaire")
        return safe

    def _check_joints_safe(self, joints):
        try:
            with self.rtde_lock:
                safe = self.rtde_c.isJointsWithinSafetyLimits(joints)
        except Exception as e:
            print(f"Vérification des joints impossible : {e}")
            safe = False
        if not safe:
            self.jog_page.set_busy(False)
            self.statusBar().showMessage("Mouvement refusé : joints non sécuritaires")
        return safe

    # --- FIN COMMANDE ROBOT ---

    def _on_action_finished(self):
        self.jog_page.set_busy(False)
        self.statusBar().showMessage("Connecté")

    def _on_action_failed(self, message):
        self.jog_page.set_busy(False)
        self.statusBar().showMessage("Erreur de déplacement")
        QMessageBox.warning(self, "Déplacement", message)
        self._handle_connection_lost()

    # --- FREEHAND ---

    def _on_freehand_toggled(self, enabled):
        if self.rtde_c is None:
            return

        try:
            if enabled:
                self.rtde_c.teachMode()
                self.statusBar().showMessage("Mode freehand activé")

            else:
                self.rtde_c.endTeachMode()
                self.statusBar().showMessage("Connecté")

        except Exception as e:
            QMessageBox.critical(self, "Mode freehand", str(e))

    # --- TCP ---

    def _on_tcp_selected(self, pose):
        if self.rtde_c is None:
            return

        try:
            self.rtde_c.setTcp(pose)

        except Exception as e:
            QMessageBox.warning(self, "TCP", f"Impossible d'appliquer ce TCP : {e}")

    def _on_tcp_added(self, name, pose):
        self.tcp_list.append((name, pose))

        self.jog_page.refresh_tcp_list(self.tcp_list)

    # --- CAPTURE TCP ---

    def _on_capture_requested(self):
        pose = self.jog_page.current_pose
        if pose is None:
            QMessageBox.information(self, "Capture", "Connecte-toi d'abord au robot.")
            return
        if self.stack.currentWidget() == self.jog_page:
            self.jog_page.fill_from_pose(pose)
        elif self.stack.currentWidget() == self.teach_page:
            self.teach_page.fill_from_pose(pose)

    # --- FERMETURE ---

    def closeEvent(self, event):
        self.health_timer.stop()

        if self.receive_worker and self.receive_worker.isRunning():
            self.receive_worker.stop()

        if self.connect_worker and self.connect_worker.isRunning():
            self.connect_worker.stop()

        if self.rtde_c is not None:
            try:
                if self.jog_page.freehand_active:
                    with self.rtde_lock:
                        self.rtde_c.endTeachMode()
            except Exception as e:
                print(f"Fin du freehand impossible : {e}")
            try:
                with self.rtde_lock:
                    self.rtde_c.disconnect()
            except Exception as e:
                print(f"Déconnexion impossible : {e}")

        if self.loadcell_worker and self.loadcell_worker.isRunning():
            self.loadcell_worker.stop_polling()

        if self.csv_file:
            self.csv_file.close()

        event.accept()


def main():
    app = QApplication(sys.argv)

    window = MainWindow()
    window.showMaximized()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
