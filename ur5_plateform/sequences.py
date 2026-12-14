"""Séquences automatiques : inertie, aéro et calibration."""

from PyQt6.QtCore import QThread
from PyQt6.QtCore import pyqtSignal
from PyQt6.QtCore import pyqtSlot
from calibration import estimer_biais_et_gravite
from config import ACCELERATION
from config import Calibration_point
from config import DEFAULT_CALIBRATION_JOINT_SPEED_DEG_S
from config import Inertia_point
from config import POSITION_MESURE
from scipy.spatial.transform import Rotation as R
import config
import math
import numpy as np


def points_balayage(axe, debut_deg, fin_deg, pas_deg):
    """axe : 0 = Rx (tangage), 1 = Ry (roulis), 2 = Rz (lacet)."""
    points = []
    for angle in np.arange(debut_deg, fin_deg + 1e-6, pas_deg):
        rotation = [0.0, 0.0, 0.0]
        rotation[axe] = math.radians(angle)
        points.append(POSITION_MESURE + rotation)
    return points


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
        for point in points_balayage(axe, config.AERO_START, config.AERO_STOP, config.AERO_STEP):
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

        config.R_LC_TO_TCP = self.calc_R_LC_TO_TCP(self.LoadCell_Data, self.TCP_horientation)
        print(config.R_LC_TO_TCP)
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
        g = config.R_LC_TO_TCP.T @ R_bt.T @ self.w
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
