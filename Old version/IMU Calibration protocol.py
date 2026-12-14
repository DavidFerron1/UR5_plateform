"""Protocole de calibration IMU avec un robot UR5 (ur_rtde).

Le robot amène l'IMU dans une série d'orientations statiques, attend la
stabilisation, puis laisse le temps d'acquérir les données.
"""

import argparse
import csv
import time

import numpy as np
import rtde_control
import rtde_receive
from scipy.spatial.transform import Rotation as R

# Position cartésienne fixe du TCP (m) ; seule l'orientation change.
TCP_POSITION = [0.30, 0.0, 0.750]

# Mouvement (moveJ) : vitesse en rad/s, accélération en rad/s²
JOINT_SPEED = 0.2
JOINT_ACCEL = 0.5

# Critère de stabilisation : norme des vitesses articulaires (rad/s)
STEADY_QD_THRESHOLD = 1e-3
STEADY_TIMEOUT = 30.0  # s
SETTLE_TIME = 0.5  # s d'attente supplémentaire pour amortir les vibrations

# Angles (roll, pitch, yaw) en degrés, rotations autour des axes FIXES X, Y, Z
# (convention RPY de Universal Robots).

# --- 6 cardinales ---
POSITIONS_6 = [
    [90.0, 0.0, 0.0],  # +Y vers le haut
    [-90.0, 0.0, 0.0],  # -Y vers le haut
    [0.0, 0.0, 0.0],  # +Z vers le haut
    [180.0, 0.0, 0.0],  # -Z vers le haut
    [0.0, 90.0, 0.0],  # +X vers le haut
    [0.0, -90.0, 0.0],  # -X vers le haut
]

# --- 12 arêtes (45°) ---
POSITIONS_12 = [
    [0.0, 45.0, 0.0],  # Inclinaison X / Z
    [0.0, -45.0, 0.0],  # Inclinaison -X / Z
    [45.0, 0.0, 0.0],  # Inclinaison Y / Z
    [-45.0, 0.0, 0.0],  # Inclinaison -Y / Z
    [0.0, 90.0, 45.0],  # Inclinaison X / Y
    [0.0, 90.0, -45.0],  # Inclinaison X / -Y
    [180.0, 45.0, 0.0],  # Inclinaison inversée X / -Z
    [180.0, -45.0, 0.0],  # Inclinaison inversée -X / -Z
    [135.0, 0.0, 0.0],  # Inclinaison inversée Y / -Z
    [-135.0, 0.0, 0.0],  # Inclinaison inversée -Y / -Z
    [0.0, -90.0, 45.0],  # Inclinaison -X / Y
    [0.0, -90.0, -45.0],  # Inclinaison -X / -Y
]

# --- 8 coins ---
POSITIONS_CORNERS = [
    [35.3, 45.0, 0.0],
    [35.3, -45.0, 0.0],
    [-35.3, 45.0, 0.0],
    [-35.3, -45.0, 0.0],
    [144.7, 45.0, 0.0],
    [144.7, -45.0, 0.0],
    [-144.7, 45.0, 0.0],
    [-144.7, -45.0, 0.0],
]

# --- 6 asymétriques ---
POSITIONS_ASYM = [
    [22.5, 22.5, 0.0],
    [-22.5, 67.5, 30.0],
    [67.5, -22.5, -30.0],
    [112.5, 45.0, 15.0],
    [-112.5, -45.0, -15.0],
    [157.5, 15.0, 45.0],
]

POSITIONS_32 = POSITIONS_6 + POSITIONS_12 + POSITIONS_CORNERS + POSITIONS_ASYM

POSITION_SETS = {6: POSITIONS_6, 12: POSITIONS_12, 32: POSITIONS_32}


def rpy_deg_to_pose(rpy_deg):
    # Convertit (roll, pitch, yaw) en degrés en pose UR [x, y, z, rx, ry, rz].
    rotvec = R.from_euler("xyz", rpy_deg, degrees=True).as_rotvec()
    return TCP_POSITION + rotvec.tolist()


def wait_until_steady(rtde_r, timeout=STEADY_TIMEOUT):
    # Attend que toutes les articulations soient à l'arrêt. Retourne False si timeout.
    start = time.time()
    while time.time() - start < timeout:
        qd = np.linalg.norm(rtde_r.getActualQd())
        if qd < STEADY_QD_THRESHOLD:
            return True
        time.sleep(0.1)
    return False


def move_to_orientation(rtde_c, rtde_r, rpy_deg):
    if rtde_r.isConnected() is False:
        print("La connexion avec le robot a été perdue")
        print("Tentative de reconnexion...")
        try:
            rtde_r.reconnect()
        except Exception as e:
            print(f"Erreur : {e}")
            return False

    # Déplace le robot vers l'orientation demandée. Retourne False si impossible.
    pose = rpy_deg_to_pose(rpy_deg)

    if hasattr(
        rtde_c, "isPoseWithinSafetyLimits"
    ) and not rtde_c.isPoseWithinSafetyLimits(pose):
        print("  /!\\ Pose hors des limites de sécurité, position ignorée.")
        return False

    # qnear = configuration actuelle -> solution IK la plus proche (évite les retournements)
    qnear = [0.0, -0.80285, -1.5708, -0.61087, 1.5708, 0.0]
    q_target = rtde_c.getInverseKinematics(pose, qnear)
    if not q_target:
        print("  /!\\ Pas de solution de cinématique inverse, position ignorée.")
        return False

    rtde_c.moveJ(
        q_target,
        JOINT_SPEED,
        JOINT_ACCEL,
    )  # bloquant par défaut

    return True


def acquire_imu_data(position_index, rtde_r, wait_time):
    """TODO : acquérir les données de l'IMU ici (moyenne de plusieurs échantillons)."""
    time.sleep(wait_time)
    return None


def point_sequence(positions, rtde_c, rtde_r, wait_time, output_csv):
    results = []

    for i, rpy in enumerate(positions, start=1):
        print(f"Position {i}/{len(positions)} : {rpy}")

        if not move_to_orientation(rtde_c, rtde_r, rpy):
            continue

        if not wait_until_steady(rtde_r):
            print(
                "  /!\\ La connexion avec le robot a été perdue ou le timeout a été dépassé. Abandon de la séquence."
            )
            return
        time.sleep(SETTLE_TIME)

        # Pose réelle du TCP = vérité terrain à associer aux mesures IMU
        actual_pose = rtde_r.getActualTCPPose()

        print("  Acquisition en cours...")
        imu_data = acquire_imu_data(i, rtde_r, wait_time)
        print("  Acquisition terminée.")

        results.append(
            {
                "index": i,
                "target_rpy_deg": rpy,
                "actual_tcp_pose": actual_pose,
                "imu": imu_data,
            }
        )

    with open(output_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "index",
                "roll_deg",
                "pitch_deg",
                "yaw_deg",
                "x",
                "y",
                "z",
                "rx",
                "ry",
                "rz",
            ]
        )
        for r in results:
            writer.writerow([r["index"], *r["target_rpy_deg"], *r["actual_tcp_pose"]])
    print(f"Poses enregistrées dans {output_csv}")


def parse_args():
    parser = argparse.ArgumentParser(description="Calibration IMU avec UR5")
    parser.add_argument("--ip", help="Adresse IP du robot UR5")
    parser.add_argument(
        "--points", type=int, choices=[6, 12, 32], help="Nombre de positions"
    )
    parser.add_argument(
        "--wait", type=float, help="Secondes d'acquisition par position"
    )
    parser.add_argument("--output", type=str, help="Fichier CSV de sortie")
    args = parser.parse_args()

    # Repli sur une saisie interactive si un argument est manquant
    if args.ip is None:
        args.ip = input("Adresse IP du robot UR5 : ").strip()
    if args.points is None:
        args.points = int(input("Nombre de positions (6, 12 ou 32) : "))
        if args.points not in POSITION_SETS:
            parser.error("Le nombre de positions doit être 6, 12 ou 32.")
    if args.wait is None:
        args.wait = float(input("Secondes d'attente / d'acquisition par position : "))
    if args.output is None:
        args.output = input("Nom du fichier CSV de sortie : ").strip()
    return args


def main():
    args = parse_args()
    positions = POSITION_SETS[args.points]

    rtde_c = None
    rtde_r = None
    try:
        print(f"Connexion au robot UR5 à l'adresse {args.ip}...")
        rtde_c = rtde_control.RTDEControlInterface(args.ip)
        rtde_r = rtde_receive.RTDEReceiveInterface(args.ip)
        print("Connexion établie.")
        point_sequence(positions, rtde_c, rtde_r, args.wait, args.output)
    except KeyboardInterrupt:
        print("\nInterruption par l'utilisateur.")
    except Exception as e:
        print(f"Erreur : {e}")
    finally:
        if rtde_c is not None:
            try:
                rtde_c.stopJ(2.0)
                rtde_c.stopScript()
                rtde_c.disconnect()
            except Exception:
                pass
        if rtde_r is not None:
            try:
                rtde_r.disconnect()
            except Exception:
                pass


if __name__ == "__main__":
    main()
