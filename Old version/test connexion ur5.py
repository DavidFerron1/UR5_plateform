"""
Application multi-pages — contrôle UR5 via RTDE
================================================================

Trois pages, avec un en-tête persistant (titre + statut de connexion) :
    1. Connexion   — entrer l'IP du robot et se connecter
    2. Jog         — TCP (X/Y/Z/RX/RY/RZ), Joint (J1-J6), Freehand,
                     bouton "Go Home", vue 3D du bras, sélecteur de TCP
    3. Teach TCP   — ajouter un nouveau TCP nommé (x,y,z,rx,ry,rz)

Dépendances : pip install PyQt6 ur_rtde pyqtgraph PyOpenGL

IMPORTANT — configuration côté teach pendant, avant de te connecter :
    Host IP (noeud "External Control")  : IP de CET ordinateur
    Custom Port                          : port choisi (ex. 50002)
    Robot en mode Remote Control (pas Local)
"""

import sys

import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal, QTimer, Qt
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
    QPushButton, QLabel, QLineEdit, QGroupBox, QStatusBar, QMessageBox,
    QStackedWidget, QComboBox, QTabWidget, QDoubleSpinBox, QFormLayout,
    QListWidget, QFrame, QSlider
)
from PyQt6.QtGui import QFont
import pyqtgraph.opengl as gl

import rtde_control
import rtde_receive


# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------

STEP_M = 0.02               # pas de translation (1 cm) par clic
ANGLE_STEP_RAD = 0.05        # pas de rotation / joint (~2.9°) par clic
ACCELERATION = 0.3
MAX_SPEED_M_S = 0.250         # plafond de sécurité du projet (vitesse linéaire)
MAX_JOINT_SPEED_DEG_S = 60    # plafond du slider de vitesse articulaire

DEFAULT_LINEAR_SPEED_MM_S = 100
DEFAULT_JOINT_SPEED_DEG_S = 17

POLL_INTERVAL_MS = 200

# Pose "maison" par défaut (radians) — À AJUSTER selon ton poste de travail
# et tes contraintes d'espace (soufflerie, etc.) avant de t'en servir.
HOME_JOINTS = [0.0, -1.57, 0.0, -1.57, 0.0, 0.0]

# Paramètres DH standards du UR5 (mètres, radians)
UR5_DH_A = [0, -0.42500, -0.39225, 0, 0, 0]
UR5_DH_D = [0.089159, 0, 0, 0.10915, 0.09465, 0.0823]
UR5_DH_ALPHA = [np.pi / 2, 0, 0, np.pi / 2, -np.pi / 2, 0]


def dh_transform(a, d, alpha, theta):
    ct, st = np.cos(theta), np.sin(theta)
    ca, sa = np.cos(alpha), np.sin(alpha)
    return np.array([
        [ct, -st * ca,  st * sa, a * ct],
        [st,  ct * ca, -ct * sa, a * st],
        [0,   sa,       ca,      d],
        [0,   0,        0,       1],
    ])


def ur5_joint_positions(joint_angles):
    T = np.eye(4)
    positions = [T[:3, 3].copy()]
    for i in range(6):
        T = T @ dh_transform(UR5_DH_A[i], UR5_DH_D[i], UR5_DH_ALPHA[i], joint_angles[i])
        positions.append(T[:3, 3].copy())
    return np.array(positions)


# ---------------------------------------------------------------------------
# Rotations (représentation axis-angle utilisée par UR) — nécessaires pour
# jogger dans le repère de l'outil plutôt que dans le repère de base.
# ---------------------------------------------------------------------------

def rotvec_to_matrix(rv):
    """Vecteur de rotation (rx,ry,rz) UR -> matrice de rotation 3x3."""
    rv = np.asarray(rv, dtype=float)
    theta = np.linalg.norm(rv)
    if theta < 1e-12:
        return np.eye(3)
    k = rv / theta
    K = np.array([
        [0, -k[2], k[1]],
        [k[2], 0, -k[0]],
        [-k[1], k[0], 0],
    ])
    return np.eye(3) + np.sin(theta) * K + (1 - np.cos(theta)) * (K @ K)


def matrix_to_rotvec(R):
    """Matrice de rotation 3x3 -> vecteur de rotation (rx,ry,rz) UR."""
    cos_theta = np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)
    theta = np.arccos(cos_theta)
    if theta < 1e-12:
        return np.zeros(3)
    factor = 1.0 / (2.0 * np.sin(theta))
    axis = factor * np.array([
        R[2, 1] - R[1, 2],
        R[0, 2] - R[2, 0],
        R[1, 0] - R[0, 1],
    ])
    return theta * axis


def elementary_rotation(axis_index: int, angle: float):
    """Matrice de rotation élémentaire autour de X (0), Y (1) ou Z (2)."""
    c, s = np.cos(angle), np.sin(angle)
    if axis_index == 0:
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    elif axis_index == 1:
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    else:
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


# ---------------------------------------------------------------------------
# Threads : connexion et actions bloquantes (moveL / moveJ)
# ---------------------------------------------------------------------------

class ConnectWorker(QThread):
    connected_ok = pyqtSignal(object, object)
    connection_failed = pyqtSignal(str)

    def __init__(self, robot_ip: str, parent=None):
        super().__init__(parent)
        self.robot_ip = robot_ip

    def run(self):
        try:
            rtde_c = rtde_control.RTDEControlInterface(self.robot_ip)
            rtde_r = rtde_receive.RTDEReceiveInterface(self.robot_ip)
        except Exception as e:
            self.connection_failed.emit(str(e))
            return
        self.connected_ok.emit(rtde_c, rtde_r)


class ActionWorker(QThread):
    """Exécute n'importe quelle fonction bloquante (moveL, moveJ, ...) dans
    un thread séparé pour ne jamais figer l'UI."""

    finished_ok = pyqtSignal()
    failed = pyqtSignal(str)

    def __init__(self, fn, parent=None):
        super().__init__(parent)
        self.fn = fn

    def run(self):
        try:
            self.fn()
        except Exception as e:
            self.failed.emit(str(e))
            return
        self.finished_ok.emit()


# ---------------------------------------------------------------------------
# En-tête persistant
# ---------------------------------------------------------------------------

class HeaderBar(QFrame):
    reconnect_requested = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setStyleSheet("background-color: #263238;")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 8)

        self.title_label = QLabel("")
        self.title_label.setStyleSheet("color: white; font-weight: bold; font-size: 16px;")
        layout.addWidget(self.title_label)

        layout.addStretch()

        self.status_label = QLabel("● Déconnecté")
        self.status_label.setStyleSheet("color: #ef5350; font-weight: bold;")
        layout.addWidget(self.status_label)

        self.reconnect_btn = QPushButton("Reconnecter")
        self.reconnect_btn.setVisible(False)
        self.reconnect_btn.clicked.connect(self.reconnect_requested.emit)
        layout.addWidget(self.reconnect_btn)

    def set_title(self, title: str):
        self.title_label.setText(title)

    def set_connected(self, connected: bool, robot_ip: str = ""):
        if connected:
            self.status_label.setText(f"● Connecté ({robot_ip})")
            self.status_label.setStyleSheet("color: #66bb6a; font-weight: bold;")
            self.reconnect_btn.setVisible(False)
        else:
            self.status_label.setText("● Déconnecté")
            self.status_label.setStyleSheet("color: #ef5350; font-weight: bold;")

    def set_connection_lost(self, robot_ip: str = ""):
        """Cas particulier : la connexion était établie mais a été coupée
        (ex. arrêt de protection) — on propose la reconnexion directement."""
        self.status_label.setText("● Connexion perdue")
        self.status_label.setStyleSheet("color: #ffa726; font-weight: bold;")
        self.reconnect_btn.setVisible(True)


# ---------------------------------------------------------------------------
# Page 1 : Connexion
# ---------------------------------------------------------------------------

class ConnectionPage(QWidget):
    connect_requested = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.addStretch()

        form_box = QGroupBox("Connexion au robot")
        form_layout = QFormLayout(form_box)

        self.ip_input = QLineEdit("192.168.0.24")
        form_layout.addRow("IP du robot :", self.ip_input)

        self.connect_btn = QPushButton("Se connecter")
        self.connect_btn.clicked.connect(
            lambda: self.connect_requested.emit(self.ip_input.text().strip())
        )
        form_layout.addRow(self.connect_btn)

        self.info_label = QLabel("")
        self.info_label.setWordWrap(True)
        form_layout.addRow(self.info_label)

        layout.addWidget(form_box)
        layout.addStretch()

    def set_status(self, message: str):
        self.info_label.setText(message)

    def set_connecting(self, connecting: bool):
        self.connect_btn.setEnabled(not connecting)


# ---------------------------------------------------------------------------
# Page 2 : Jog (TCP / Joint / Freehand) + vue 3D + sélecteur de TCP
# ---------------------------------------------------------------------------

class JogPage(QWidget):
    action_requested = pyqtSignal(object)   # fonction à exécuter dans ActionWorker
    freehand_toggled = pyqtSignal(bool)
    tcp_selected = pyqtSignal(list)         # pose [x,y,z,rx,ry,rz] du TCP choisi

    def __init__(self, parent=None):
        super().__init__(parent)
        self.current_pose = None     # pose TCP courante
        self.current_joints = None   # angles de joints courants
        self.freehand_active = False
        self.busy = False            # True pendant qu'un mouvement est en cours

        self.linear_speed_m_s = DEFAULT_LINEAR_SPEED_MM_S / 1000.0
        self.joint_speed_rad_s = float(np.radians(DEFAULT_JOINT_SPEED_DEG_S))
        self.jog_frame = "base"      # "base" ou "tool"

        self._pending_hold_action = None
        self.hold_timer = QTimer(self)
        self.hold_timer.setInterval(150)   # fréquence des pas en mode "hold"
        self.hold_timer.timeout.connect(self._on_hold_tick)

        root = QVBoxLayout(self)

        # --- Rangée du haut : sélecteur de TCP + Go Home ---
        top_row = QHBoxLayout()
        top_row.addWidget(QLabel("TCP actif :"))
        self.tcp_combo = QComboBox()
        self.tcp_combo.addItem("Par défaut (bride)", [0, 0, 0, 0, 0, 0])
        self.tcp_combo.currentIndexChanged.connect(self._on_tcp_combo_changed)
        top_row.addWidget(self.tcp_combo, stretch=1)

        top_row.addWidget(QLabel("Repère :"))
        self.frame_combo = QComboBox()
        self.frame_combo.addItem("Base", "base")
        self.frame_combo.addItem("Outil (TCP)", "tool")
        self.frame_combo.currentIndexChanged.connect(self._on_frame_combo_changed)
        top_row.addWidget(self.frame_combo)

        self.home_btn = QPushButton("Go Home")
        self.home_btn.clicked.connect(self._on_home_clicked)
        top_row.addWidget(self.home_btn)
        root.addLayout(top_row)

        # --- Sliders de vitesse max ---
        speed_box = QGroupBox("Vitesse max")
        speed_layout = QGridLayout(speed_box)

        speed_layout.addWidget(QLabel("Linéaire :"), 0, 0)
        self.linear_speed_slider = QSlider(Qt.Orientation.Horizontal)
        self.linear_speed_slider.setMinimum(1)
        self.linear_speed_slider.setMaximum(int(MAX_SPEED_M_S * 1000))
        self.linear_speed_slider.setValue(DEFAULT_LINEAR_SPEED_MM_S)
        self.linear_speed_slider.valueChanged.connect(self._on_linear_speed_changed)
        speed_layout.addWidget(self.linear_speed_slider, 0, 1)
        self.linear_speed_label = QLabel(f"{DEFAULT_LINEAR_SPEED_MM_S} mm/s")
        speed_layout.addWidget(self.linear_speed_label, 0, 2)

        speed_layout.addWidget(QLabel("Articulaire :"), 1, 0)
        self.joint_speed_slider = QSlider(Qt.Orientation.Horizontal)
        self.joint_speed_slider.setMinimum(1)
        self.joint_speed_slider.setMaximum(MAX_JOINT_SPEED_DEG_S)
        self.joint_speed_slider.setValue(DEFAULT_JOINT_SPEED_DEG_S)
        self.joint_speed_slider.valueChanged.connect(self._on_joint_speed_changed)
        speed_layout.addWidget(self.joint_speed_slider, 1, 1)
        self.joint_speed_label = QLabel(f"{DEFAULT_JOINT_SPEED_DEG_S} °/s")
        speed_layout.addWidget(self.joint_speed_label, 1, 2)

        root.addWidget(speed_box)

        # --- Onglets de mode ---
        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_tcp_tab(), "TCP")
        self.tabs.addTab(self._build_joint_tab(), "Joint")
        self.tabs.addTab(self._build_freehand_tab(), "Freehand")
        root.addWidget(self.tabs)

        # --- Vue 3D (toujours visible, peu importe l'onglet) ---
        self.gl_view = gl.GLViewWidget()
        self.gl_view.setFixedHeight(240)
        self.gl_view.setCameraPosition(distance=1.5, elevation=20, azimuth=45)
        grid_floor = gl.GLGridItem()
        grid_floor.setSize(1.5, 1.5)
        grid_floor.setSpacing(0.1, 0.1)
        self.gl_view.addItem(grid_floor)
        self.arm_line = gl.GLLinePlotItem(
            pos=np.zeros((7, 3)), color=(0.1, 0.5, 0.9, 1.0), width=4, antialias=True
        )
        self.gl_view.addItem(self.arm_line)
        self.joint_points = gl.GLScatterPlotItem(
            pos=np.zeros((7, 3)), color=(0.9, 0.2, 0.2, 1.0), size=10
        )
        self.gl_view.addItem(self.joint_points)
        root.addWidget(self.gl_view)

        self.set_controls_enabled(False)

    # ---------- Construction des onglets ----------

    def _build_tcp_tab(self) -> QWidget:
        w = QWidget()
        grid = QGridLayout(w)
        self.tcp_jog_buttons = []
        axes = ["X", "Y", "Z", "RX", "RY", "RZ"]
        for i, axis in enumerate(axes):
            grid.addWidget(QLabel(axis), i, 0)
            minus_btn = QPushButton("−")
            plus_btn = QPushButton("+")
            minus_btn.pressed.connect(lambda a=i: self._start_hold(("tcp", a, -1)))
            minus_btn.released.connect(self._stop_hold)
            plus_btn.pressed.connect(lambda a=i: self._start_hold(("tcp", a, +1)))
            plus_btn.released.connect(self._stop_hold)
            grid.addWidget(minus_btn, i, 1)
            grid.addWidget(plus_btn, i, 2)
            self.tcp_jog_buttons += [minus_btn, plus_btn]
        return w

    def _build_joint_tab(self) -> QWidget:
        w = QWidget()
        grid = QGridLayout(w)
        self.joint_jog_buttons = []
        for i in range(6):
            grid.addWidget(QLabel(f"J{i + 1}"), i, 0)
            minus_btn = QPushButton("−")
            plus_btn = QPushButton("+")
            minus_btn.pressed.connect(lambda a=i: self._start_hold(("joint", a, -1)))
            minus_btn.released.connect(self._stop_hold)
            plus_btn.pressed.connect(lambda a=i: self._start_hold(("joint", a, +1)))
            plus_btn.released.connect(self._stop_hold)
            grid.addWidget(minus_btn, i, 1)
            grid.addWidget(plus_btn, i, 2)
            self.joint_jog_buttons += [minus_btn, plus_btn]
        return w

    def _build_freehand_tab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        info = QLabel(
            "En mode freehand, le robot relâche ses freins et compense la "
            "gravité — tu peux le déplacer directement à la main.\n"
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

    # ---------- Interactions (hold-to-jog) ----------

    def _start_hold(self, action):
        """Démarre un mouvement répété tant que le bouton reste appuyé."""
        self._pending_hold_action = action
        self._on_hold_tick()          # premier pas immédiat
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

    def _emit_tcp_jog(self, axis_index: int, direction: int):
        if self.current_pose is None:
            return

        current_pos = np.array(self.current_pose[:3])
        current_rotvec = np.array(self.current_pose[3:])
        R_cur = rotvec_to_matrix(current_rotvec)

        if axis_index < 3:
            # Translation
            delta_local = np.zeros(3)
            delta_local[axis_index] = direction * STEP_M
            if self.jog_frame == "tool":
                delta_base = R_cur @ delta_local
            else:
                delta_base = delta_local
            new_pos = current_pos + delta_base
            new_rotvec = current_rotvec
        else:
            # Rotation
            rot_axis = axis_index - 3
            angle = direction * ANGLE_STEP_RAD
            R_delta = elementary_rotation(rot_axis, angle)
            if self.jog_frame == "tool":
                R_new = R_cur @ R_delta   # rotation autour de l'axe local de l'outil
            else:
                R_new = R_delta @ R_cur   # rotation autour de l'axe fixe de la base
            new_pos = current_pos
            new_rotvec = matrix_to_rotvec(R_new)

        target_pose = [float(v) for v in (list(new_pos) + list(new_rotvec))]
        speed = min(self.linear_speed_m_s, MAX_SPEED_M_S)
        self.action_requested.emit(("moveL", target_pose, speed, ACCELERATION))

    def _emit_joint_jog(self, joint_index: int, direction: int):
        if self.current_joints is None:
            return
        target_joints = list(self.current_joints)
        target_joints[joint_index] += direction * ANGLE_STEP_RAD
        self.action_requested.emit(("moveJ", target_joints, self.joint_speed_rad_s, ACCELERATION))

    def set_busy(self, busy: bool):
        self.busy = busy

    def _on_linear_speed_changed(self, value_mm_s: int):
        self.linear_speed_m_s = value_mm_s / 1000.0
        self.linear_speed_label.setText(f"{value_mm_s} mm/s")

    def _on_joint_speed_changed(self, value_deg_s: int):
        self.joint_speed_rad_s = float(np.radians(value_deg_s))
        self.joint_speed_label.setText(f"{value_deg_s} °/s")

    def _on_frame_combo_changed(self, index: int):
        self.jog_frame = self.frame_combo.itemData(index)

    def _on_home_clicked(self):
        self.action_requested.emit(("moveJ", list(HOME_JOINTS), self.joint_speed_rad_s, ACCELERATION))

    def _on_freehand_toggled(self, checked: bool):
        self.freehand_active = checked
        self.freehand_btn.setText(
            "Désactiver le mode freehand" if checked else "Activer le mode freehand"
        )
        self.freehand_toggled.emit(checked)
        # En freehand, les autres commandes de mouvement n'ont pas de sens
        self._set_jog_buttons_enabled(not checked)

    def _on_tcp_combo_changed(self, index: int):
        pose = self.tcp_combo.itemData(index)
        if pose is not None:
            self.tcp_selected.emit(pose)

    # ---------- Mise à jour depuis l'extérieur ----------

    def refresh_tcp_list(self, tcp_list):
        """tcp_list : liste de tuples (nom, [x,y,z,rx,ry,rz])."""
        current_name = self.tcp_combo.currentText()
        self.tcp_combo.blockSignals(True)
        self.tcp_combo.clear()
        self.tcp_combo.addItem("Par défaut (bride)", [0, 0, 0, 0, 0, 0])
        for name, pose in tcp_list:
            self.tcp_combo.addItem(name, pose)
        idx = self.tcp_combo.findText(current_name)
        if idx >= 0:
            self.tcp_combo.setCurrentIndex(idx)
        self.tcp_combo.blockSignals(False)

    def update_state(self, pose, joints):
        self.current_pose = pose
        self.current_joints = joints
        positions = ur5_joint_positions(joints)
        self.arm_line.setData(pos=positions)
        self.joint_points.setData(pos=positions)

    def set_controls_enabled(self, enabled: bool):
        self.home_btn.setEnabled(enabled)
        self.freehand_btn.setEnabled(enabled)
        self.tcp_combo.setEnabled(enabled)
        self._set_jog_buttons_enabled(enabled)

    def _set_jog_buttons_enabled(self, enabled: bool):
        for btn in self.tcp_jog_buttons + self.joint_jog_buttons:
            btn.setEnabled(enabled)


# ---------------------------------------------------------------------------
# Page 3 : Teach TCP
# ---------------------------------------------------------------------------

class TeachTCPPage(QWidget):
    tcp_added = pyqtSignal(str, list)
    capture_requested = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        root = QVBoxLayout(self)

        form_box = QGroupBox("Nouveau TCP")
        form = QFormLayout(form_box)

        self.name_input = QLineEdit()
        form.addRow("Nom :", self.name_input)

        self.spin_boxes = {}
        for axis in ["X", "Y", "Z", "RX", "RY", "RZ"]:
            spin = QDoubleSpinBox()
            spin.setDecimals(4)
            spin.setRange(-3.5, 3.5)
            spin.setSingleStep(0.001)
            form.addRow(f"{axis} :", spin)
            self.spin_boxes[axis] = spin

        capture_btn = QPushButton("Capturer la pose actuelle")
        capture_btn.clicked.connect(self.capture_requested.emit)
        form.addRow(capture_btn)

        add_btn = QPushButton("Ajouter à la liste des TCP")
        add_btn.clicked.connect(self._on_add_clicked)
        form.addRow(add_btn)

        root.addWidget(form_box)

        list_box = QGroupBox("TCP enregistrés")
        list_layout = QVBoxLayout(list_box)
        self.tcp_list_widget = QListWidget()
        list_layout.addWidget(self.tcp_list_widget)
        root.addWidget(list_box)

    def _on_add_clicked(self):
        name = self.name_input.text().strip()
        if not name:
            QMessageBox.warning(self, "Nom manquant", "Donne un nom à ce TCP avant de l'ajouter.")
            return
        pose = [self.spin_boxes[a].value() for a in ["X", "Y", "Z", "RX", "RY", "RZ"]]
        self.tcp_added.emit(name, pose)
        self.tcp_list_widget.addItem(f"{name} : {['%.4f' % v for v in pose]}")
        self.name_input.clear()

    def fill_from_pose(self, pose):
        for axis, value in zip(["X", "Y", "Z", "RX", "RY", "RZ"], pose):
            self.spin_boxes[axis].setValue(value)


# ---------------------------------------------------------------------------
# Fenêtre principale
# ---------------------------------------------------------------------------

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Contrôle UR5")
        self.resize(600, 760)

        self.rtde_c = None
        self.rtde_r = None
        self.robot_ip = ""
        self.connect_worker = None
        self.action_worker = None
        self.tcp_list = []  # [(nom, [x,y,z,rx,ry,rz]), ...]

        self.poll_timer = QTimer(self)
        self.poll_timer.setInterval(POLL_INTERVAL_MS)
        self.poll_timer.timeout.connect(self._on_poll_tick)

        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        self.header = HeaderBar()
        self.header.reconnect_requested.connect(self._on_reconnect_requested)
        root.addWidget(self.header)

        nav_row = QHBoxLayout()
        nav_row.setContentsMargins(8, 6, 8, 6)
        self.nav_buttons = {}
        for name in ["Connexion", "Jog", "Teach TCP"]:
            btn = QPushButton(name)
            btn.clicked.connect(lambda _, n=name: self._go_to_page(n))
            nav_row.addWidget(btn)
            self.nav_buttons[name] = btn
        nav_container = QWidget()
        nav_container.setLayout(nav_row)
        root.addWidget(nav_container)

        self.stack = QStackedWidget()
        self.connection_page = ConnectionPage()
        self.jog_page = JogPage()
        self.teach_page = TeachTCPPage()
        self.stack.addWidget(self.connection_page)
        self.stack.addWidget(self.jog_page)
        self.stack.addWidget(self.teach_page)
        root.addWidget(self.stack)

        self.setStatusBar(QStatusBar())

        self.connection_page.connect_requested.connect(self._on_connect_requested)
        self.jog_page.action_requested.connect(self._on_action_requested)
        self.jog_page.freehand_toggled.connect(self._on_freehand_toggled)
        self.jog_page.tcp_selected.connect(self._on_tcp_selected)
        self.teach_page.tcp_added.connect(self._on_tcp_added)
        self.teach_page.capture_requested.connect(self._on_capture_requested)

        self._go_to_page("Connexion")

    # ---------- Navigation ----------

    def _go_to_page(self, name: str):
        index = {"Connexion": 0, "Jog": 1, "Teach TCP": 2}[name]
        self.stack.setCurrentIndex(index)
        self.header.set_title(name)

    # ---------- Connexion ----------

    def _on_connect_requested(self, ip: str):
        self.robot_ip = ip
        self.connection_page.set_connecting(True)
        self.connection_page.set_status(f"Connexion à {ip}...")

        self.connect_worker = ConnectWorker(ip)
        self.connect_worker.connected_ok.connect(self._on_connected_ok)
        self.connect_worker.connection_failed.connect(self._on_connection_failed)
        self.connect_worker.start()

    def _on_connected_ok(self, rtde_c, rtde_r):
        self.rtde_c = rtde_c
        self.rtde_r = rtde_r
        self.header.set_connected(True, self.robot_ip)
        self.connection_page.set_connecting(False)
        self.connection_page.set_status("Connecté.")
        self.jog_page.set_controls_enabled(True)
        self.poll_timer.start()
        self._go_to_page("Jog")

    def _on_connection_failed(self, message: str):
        self.connection_page.set_connecting(False)
        self.connection_page.set_status("Échec de connexion.")
        self.header.set_connected(False)
        QMessageBox.critical(self, "Connexion", message)

    # ---------- Rafraîchissement d'état ----------

    def _on_poll_tick(self):
        if self.rtde_r is None:
            return
        try:
            pose = self.rtde_r.getActualTCPPose()
            joints = self.rtde_r.getActualQ()
        except Exception:
            self._handle_connection_lost()
            return
        self.jog_page.update_state(pose, joints)

    def _handle_connection_lost(self):
        self.poll_timer.stop()
        self.header.set_connection_lost(self.robot_ip)
        self.statusBar().showMessage(
            "Connexion perdue — reprends (Play) le programme External Control "
            "sur le pendant, puis clique sur Reconnecter."
        )
        self.jog_page.set_controls_enabled(False)

    def _on_reconnect_requested(self):
        if not self.robot_ip:
            return
        self.statusBar().showMessage(f"Reconnexion à {self.robot_ip}...")
        self.connect_worker = ConnectWorker(self.robot_ip)
        self.connect_worker.connected_ok.connect(self._on_connected_ok)
        self.connect_worker.connection_failed.connect(self._on_reconnect_failed)
        self.connect_worker.start()

    def _on_reconnect_failed(self, message: str):
        self.header.set_connection_lost(self.robot_ip)
        self.statusBar().showMessage("Échec de la reconnexion")
        QMessageBox.warning(
            self, "Reconnexion",
            f"{message}\n\nVérifie que le programme External Control est bien "
            f"en cours d'exécution (Play) sur le pendant, et que le robot est "
            f"en mode Remote Control."
        )

    # ---------- Actions de mouvement (jog TCP / joint / go home) ----------

    def _on_action_requested(self, action):
        if self.rtde_c is None:
            return
        kind = action[0]

        if kind == "moveL":
            _, target_pose, speed, accel = action
            if not self._check_pose_safe(target_pose):
                return
            fn = lambda: self.rtde_c.moveL(target_pose, speed, accel)
        elif kind == "moveJ":
            _, target_joints, speed, accel = action
            if not self._check_joints_safe(target_joints):
                return
            fn = lambda: self.rtde_c.moveJ(target_joints, speed, accel)
        else:
            return

        # Mémorisé pour mise à jour optimiste de l'état dès que le mouvement
        # se termine — sans ça, le prochain "tick" du hold peut recalculer sa
        # cible à partir d'une position pas encore rafraîchie par le polling.
        self._last_action_kind = kind
        self._last_action_target = target_pose if kind == "moveL" else target_joints

        self.jog_page.set_busy(True)
        self.statusBar().showMessage("Déplacement en cours...")

        self.action_worker = ActionWorker(fn)
        self.action_worker.finished_ok.connect(self._on_action_finished)
        self.action_worker.failed.connect(self._on_action_failed)
        self.action_worker.start()

    def _check_pose_safe(self, pose) -> bool:
        try:
            safe = self.rtde_c.isPoseWithinSafetyLimits(pose)
        except Exception:
            # Fonction indisponible (ancienne version d'ur_rtde) : on laisse
            # passer plutôt que de bloquer tout mouvement.
            return True
        if not safe:
            self.jog_page.set_busy(False)
            self.statusBar().showMessage(
                "Mouvement refusé : pose hors des limites de sécurité / non atteignable"
            )
        return safe

    def _check_joints_safe(self, joints) -> bool:
        try:
            safe = self.rtde_c.isJointsWithinSafetyLimits(joints)
        except Exception:
            return True
        if not safe:
            self.jog_page.set_busy(False)
            self.statusBar().showMessage(
                "Mouvement refusé : configuration hors des limites de sécurité"
            )
        return safe

    def _on_action_finished(self):
        # Mise à jour immédiate de l'état affiché/utilisé pour le prochain jog,
        # sans attendre le prochain tick du polling (jusqu'à 200 ms plus tard).
        if self._last_action_kind == "moveL":
            self.jog_page.current_pose = self._last_action_target
        elif self._last_action_kind == "moveJ":
            self.jog_page.current_joints = self._last_action_target
            positions = ur5_joint_positions(self._last_action_target)
            self.jog_page.arm_line.setData(pos=positions)
            self.jog_page.joint_points.setData(pos=positions)

        self.jog_page.set_busy(False)
        self.statusBar().showMessage("Connecté")

    def _on_action_failed(self, message: str):
        self.jog_page.set_busy(False)
        self.statusBar().showMessage("Erreur de déplacement")
        QMessageBox.warning(self, "Déplacement", message)
        # Un moveL/moveJ qui échoue juste après un arrêt de protection est
        # généralement le signe que le script RTDE ne tourne plus côté robot.
        self._handle_connection_lost()

    # ---------- Freehand ----------

    def _on_freehand_toggled(self, enabled: bool):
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

    # ---------- TCP ----------

    def _on_tcp_selected(self, pose):
        if self.rtde_c is None:
            return
        try:
            self.rtde_c.setTcp(pose)
        except Exception as e:
            QMessageBox.warning(self, "TCP", f"Impossible d'appliquer ce TCP : {e}")

    def _on_tcp_added(self, name: str, pose: list):
        self.tcp_list.append((name, pose))
        self.jog_page.refresh_tcp_list(self.tcp_list)

    def _on_capture_requested(self):
        if self.rtde_r is None:
            QMessageBox.information(self, "Capture", "Connecte-toi d'abord au robot.")
            return
        pose = self.rtde_r.getActualTCPPose()
        self.teach_page.fill_from_pose(pose)

    # ---------- Fermeture ----------

    def closeEvent(self, event):
        self.poll_timer.stop()
        if self.rtde_c is not None:
            try:
                if self.jog_page.freehand_active:
                    self.rtde_c.endTeachMode()
            except Exception:
                pass
            self.rtde_c.disconnect()
        if self.rtde_r is not None:
            self.rtde_r.disconnect()
        event.accept()


def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()