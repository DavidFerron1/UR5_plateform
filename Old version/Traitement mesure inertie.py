import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt

# ============================================================
# CONFIGURATION
# ============================================================

fichier = r"C:\Users\admin\Downloads\mesure_inertie_aluminiumCM_8.csv"

FS_LOADCELL = 1000  # Fréquence de la loadcell (Hz)
FS_ROBOT = 380  # Fréquence de position/vitesse (Hz)
CUTOFF_HZ = 5  # Filtre passe-bas loadcell (Hz)

WINDOW_SIZE = 50  # 10 échantillons à 125 Hz = 80 ms

# ============================================================
# FILTRE PASSE-BAS BUTTERWORTH
# ============================================================


def low_pass_filter(data, cutoff=CUTOFF_HZ, fs=FS_LOADCELL):
    """
    Filtre passe-bas Butterworth d'ordre 3.
    Application dans les deux sens pour éviter le déphasage.
    data : tableau NumPy de forme (N, 6).
    """
    sos = butter(3, cutoff, btype="low", fs=fs, output="sos")
    return sosfiltfilt(sos, data, axis=0)


# ============================================================
# CHARGEMENT ET NETTOYAGE
# ============================================================

df = pd.read_csv(fichier)

df.columns = (
    df.columns.str.replace("**", "", regex=False)
    .str.replace("&#x5A;", "Z", regex=False)
    .str.strip()
)

channels = ["Fx", "Fy", "Fz", "Tx", "Ty", "Tz"]

linear_velocities = ["Vx", "Vy", "Vz"]
angular_velocities = ["Vrx", "Vry", "Vrz"]

# Positions TCP, si présentes
position_columns = ["X", "Y", "Z"]
orientation_columns = ["Rx", "Ry", "Rz"]

robot_columns = (
    linear_velocities + angular_velocities + position_columns + orientation_columns
)

required_columns = ["timestamp"] + channels + angular_velocities
missing_columns = [c for c in required_columns if c not in df.columns]

if missing_columns:
    raise ValueError(f"Colonnes manquantes dans le CSV : {missing_columns}")

# Conversion numérique
for channel in channels + robot_columns:
    if channel in df.columns:
        df[channel] = pd.to_numeric(df[channel], errors="coerce")

timestamp = pd.to_numeric(df["timestamp"], errors="raise")

# Timestamp en nanosecondes
temps_complet = (timestamp.to_numpy(dtype=np.float64) - float(timestamp.iloc[0])) * 1e-9

if not np.all(np.isfinite(temps_complet)) or not np.all(np.diff(temps_complet) > 0):
    raise ValueError(
        "Les timestamps doivent être finis, strictement croissants et uniques."
    )

# ============================================================
# DONNÉES LOADCELL : 1000 Hz
# ============================================================

temps_loadcell = temps_complet.copy()

valid = df[channels].notna().all(axis=1).to_numpy()

if valid.sum() < 10:
    raise ValueError("Pas assez de mesures valides pour filtrer la loadcell.")

# Sauvegarder les données brutes
for channel in channels:
    df[channel + "_raw"] = df[channel].copy()

# Filtrer uniquement les données de la loadcell
filtered_data = low_pass_filter(
    df.loc[valid, channels].to_numpy(dtype=np.float64), cutoff=CUTOFF_HZ, fs=FS_LOADCELL
)

for i, channel in enumerate(channels):
    df.loc[valid, channel] = filtered_data[:, i]

dt_valid = np.diff(temps_loadcell[valid])

print(f"fs réelle des lignes valides : {1 / np.mean(dt_valid):.1f} Hz")

# Nombre total de mesures
nb_mesures = len(temps_loadcell)

# Durée totale d'acquisition en secondes
temps_total = temps_loadcell[-1] - temps_loadcell[0]

# Fréquence globale
fs_globale = (nb_mesures - 1) / temps_total

print(f"Nombre total de mesures : {nb_mesures}")
print(f"Durée totale : {temps_total:.6f} s")
print(f"Fréquence globale : {fs_globale:.2f} Hz")
print(f"Période moyenne : {1000 / fs_globale:.4f} ms")

# ============================================================
# DONNÉES ROBOT : FRÉQUENCE RÉELLE
# ============================================================

# Colonnes permettant de détecter les mises à jour du robot
robot_columns = (
    linear_velocities + angular_velocities + position_columns + orientation_columns
)

# Détecter les lignes où les données du robot changent
robot_data = df[robot_columns].to_numpy(dtype=np.float64)

changement = np.zeros(len(df), dtype=bool)
changement[0] = True

changement[1:] = np.any(robot_data[1:] != robot_data[:-1], axis=1)

indices_robot = np.flatnonzero(changement)

temps_robot = temps_complet[indices_robot]
df_robot = df.iloc[indices_robot].copy().reset_index(drop=True)

# Fréquence réellement observée
dt_robot = np.diff(temps_robot)
dt_robot = dt_robot[np.isfinite(dt_robot) & (dt_robot > 0)]

if len(dt_robot) == 0:
    raise ValueError("Impossible de déterminer la fréquence réelle du robot.")

FS_ROBOT_REEL = 1.0 / np.mean(dt_robot)

print(f"Fréquence robot estimée : {FS_ROBOT_REEL:.2f} Hz")
print(f"Période moyenne robot : {1000 / FS_ROBOT_REEL:.2f} ms")

# ============================================================
# ACCÉLÉRATIONS ANGULAIRES
# ============================================================

from scipy.signal import savgol_filter

DT = 1.0 / FS_ROBOT_REEL
WINDOW = 195  # impair ; ~0.25 s
POLY = 3  # ordre du polynôme local (2 ou 3)

for axe in angular_velocities:
    vitesse = df_robot[axe].to_numpy(dtype=np.float64)
    acceleration = np.full(len(vitesse), np.nan)

    # Traiter séparément chaque segment sans NaN
    ok = np.isfinite(vitesse)
    idx = np.flatnonzero(ok)
    if len(idx) >= WINDOW:
        cuts = np.flatnonzero(np.diff(idx) > 1) + 1
        for seg in np.split(idx, cuts):
            if len(seg) >= WINDOW:
                acceleration[seg] = savgol_filter(
                    vitesse[seg], WINDOW, POLY, deriv=1, delta=DT, mode="interp"
                )

    df_robot["A" + axe[1:]] = acceleration

# ============================================================
# IDENTIFICATION DE LA MATRICE D'INERTIE (MOINDRES CARRÉS)
#
# Hypothèses :
#  - couples loadcell = objet seul, tarés, repère BASE
#  - rotations autour du centre de masse de l'objet (CdM immobile)
# Modèle dans le repère TCP/objet :
#       SIGNE · T_tcp = I_cm·α_tcp + ω_tcp × (I_cm·ω_tcp)
# ============================================================

from scipy.spatial.transform import Rotation

# La loadcell mesure la réaction (effort de l'objet sur le capteur), donc
# de signe opposé au couple appliqué à l'objet : SIGNE_COUPLE = -1.
SIGNE_COUPLE = -1.0

# Retard de l'accélération (échantillons à 125 Hz). Valeur par défaut :
# WINDOW_SIZE // 2. Le balayage ci-dessous aide à trouver la meilleure valeur.
DELAY = WINDOW_SIZE // 2
colonnes_requises = orientation_columns + angular_velocities + ["Arx", "Ary", "Arz"]
manquantes = [c for c in colonnes_requises if c not in df_robot.columns]
if manquantes:
    raise ValueError(f"Colonnes manquantes pour l'identification : {manquantes}")

R_bt = Rotation.from_rotvec(
    df_robot[orientation_columns].to_numpy(dtype=np.float64)
).as_matrix()  # (N,3,3) : TCP -> base

omega_base = df_robot[angular_velocities].to_numpy(dtype=np.float64)
alpha_base = df_robot[["Arx", "Ary", "Arz"]].to_numpy(dtype=np.float64)
T_base = df_robot[["Tx", "Ty", "Tz"]].to_numpy(dtype=np.float64)  # filtrés

# base -> TCP : v_tcp = R^T · v_base
omega_tcp = np.einsum("nji,nj->ni", R_bt, omega_base)
T_tcp = SIGNE_COUPLE * np.einsum("nji,nj->ni", R_bt, T_base)

BASES = [
    np.array([[1, 0, 0], [0, 0, 0], [0, 0, 0]], float),  # Ixx
    np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]], float),  # Iyy
    np.array([[0, 0, 0], [0, 0, 0], [0, 0, 1]], float),  # Izz
    np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]], float),  # Ixy
    np.array([[0, 0, 1], [0, 0, 0], [1, 0, 0]], float),  # Ixz
    np.array([[0, 0, 0], [0, 0, 1], [0, 1, 0]], float),  # Iyz
]


def decaler(x, d):
    """Renvoie y tel que y[n] = x[n + d] (NaN hors limites)."""
    y = np.full_like(x, np.nan)
    if d > 0:
        y[:-d] = x[d:]
    elif d < 0:
        y[-d:] = x[:d]
    else:
        y[:] = x
    return y


def bloc_regresseur(w, a):
    cols = [E @ a + np.cross(w, E @ w) for E in BASES]
    return np.column_stack(cols)


def identifier(delay):
    # On décale l'accélération dans le repère base, puis on la tourne avec
    # l'orientation à l'instant du couple.
    alpha_tcp = np.einsum("nji,nj->ni", R_bt, decaler(alpha_base, delay))
    masque = (
        np.isfinite(omega_tcp).all(axis=1)
        & np.isfinite(alpha_tcp).all(axis=1)
        & np.isfinite(T_tcp).all(axis=1)
    )
    idx = np.flatnonzero(masque)
    if len(idx) < 50:
        return None
    A = np.vstack([bloc_regresseur(omega_tcp[n], alpha_tcp[n]) for n in idx])
    b = T_tcp[idx].reshape(-1)
    theta, _, rang, _ = np.linalg.lstsq(A, b, rcond=None)
    residus = (b - A @ theta).reshape(-1, 3)
    b_mat = b.reshape(-1, 3)
    ss_tot = np.sum((b_mat - b_mat.mean(axis=0)) ** 2, axis=0)
    r2 = 1 - np.sum(residus**2, axis=0) / ss_tot
    normes = np.linalg.norm(A, axis=0)
    cond = np.linalg.cond(A / np.where(normes > 0, normes, 1))
    return dict(
        delay=delay,
        idx=idx,
        A=A,
        b=b,
        theta=theta,
        rang=rang,
        r2=r2,
        rmse=np.sqrt(np.mean(residus**2, axis=0)),
        cond=cond,
    )


res = identifier(0)
if res is None:
    raise ValueError("Pas assez d'échantillons valides pour les moindres carrés.")

Ixx, Iyy, Izz, Ixy, Ixz, Iyz = res["theta"]
I_mat = np.array(
    [
        [Ixx, Ixy, Ixz],
        [Ixy, Iyy, Iyz],
        [Ixz, Iyz, Izz],
    ]
)
valeurs_propres = np.linalg.eigvalsh(I_mat)

print(f"\n========== INERTIE (moindres carrés) ==========")
print(f"Échantillons utilisés : {len(res['idx'])} / {len(df_robot)}")
print(f"Rang : {res['rang']} / 6   |   conditionnement : {res['cond']:.2f}")
print("Matrice d'inertie dans le repère TCP, au CdM (kg·m²) :")
print(np.array2string(I_mat, formatter={"float_kind": lambda x: f"{x: .6f}"}))
print(f"RMSE résiduel (N·m) [Tx Ty Tz] : {res['rmse']}")
print(f"R² [Tx Ty Tz] : {res['r2']}")

if np.any(valeurs_propres <= 0):
    print("ATTENTION : matrice non définie positive -> vérifier le signe / le retard.")

moments_principaux, axes_principaux = np.linalg.eigh(I_mat)
print("Moments principaux (kg·m²) :", moments_principaux)
print("Axes principaux (colonnes, repère TCP) :")
print(np.array2string(axes_principaux, formatter={"float_kind": lambda x: f"{x: .4f}"}))

# ---------- Measured vs model plot (base frame) ----------
T_pred_tcp = np.full_like(T_tcp, np.nan)
T_pred_tcp[res["idx"]] = (res["A"] @ res["theta"]).reshape(-1, 3)
T_pred_base = np.einsum("nij,nj->ni", R_bt, T_pred_tcp)

fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
for i, axe in enumerate(["Tx", "Ty", "Tz"]):
    axes[i].plot(
        temps_robot,
        SIGNE_COUPLE * T_base[:, i],
        label="Measured (filtered, sign-corrected)",
    )
    axes[i].plot(temps_robot, T_pred_base[:, i], "--", label="Model")

    axes[i].legend()
    axes[i].grid(True)
axes[0].set_ylabel(f"Mx (N·m)")
axes[1].set_ylabel(f"My (N·m)")
axes[2].set_ylabel(f"Mz (N·m)")
axes[-1].set_xlabel("Elapsed time (s)")
fig.suptitle("Inertia identification — measured vs model torques (base frame)")
plt.tight_layout()
# ============================================================
# INFORMATIONS
# ============================================================

dt_loadcell = np.diff(temps_loadcell)
dt_robot = np.diff(temps_robot)

print("\n========== LOADCELL ==========")
print(f"Nombre d'échantillons CSV : {len(df)}")
print(f"Fréquence nominale : {FS_LOADCELL} Hz")
print(f"Fréquence réelle moyenne : {1 / np.mean(dt_loadcell):.2f} Hz")
print(f"Filtre passe-bas : {CUTOFF_HZ} Hz")

print("\n========== ROBOT ==========")
print(f"Nombre d'échantillons robot : {len(df_robot)}")
print(f"Fréquence nominale : {FS_ROBOT} Hz")

if len(dt_robot) > 0:
    print(f"Fréquence réelle moyenne : {1 / np.mean(dt_robot):.2f} Hz")

print(f"Durée des mesures : {temps_complet[-1]:.3f} s")
print(f"Fenêtre accélération : " f"{WINDOW_SIZE / FS_ROBOT * 1000:.1f} ms")

# ============================================================
# PLOT 2: LOAD CELL TORQUES
# ============================================================

plt.figure("Torques", figsize=(12, 5))

for axe in ["Tx", "Ty", "Tz"]:
    plt.plot(temps_loadcell, df[axe], label=axe)

plt.xlabel("Elapsed time (s)")
plt.ylabel("Torque (N·m)")
plt.title(f"Load cell torques — filtered at {CUTOFF_HZ} Hz")
plt.legend()
plt.grid(True)
plt.tight_layout()

# ============================================================
# PLOT 3: RAW / FILTERED TORQUES
# ============================================================

fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)

for i, axe in enumerate(["Tx", "Ty", "Tz"]):
    axes[i].plot(temps_loadcell, df[axe + "_raw"], label="Raw", alpha=0.5)
    axes[i].plot(temps_loadcell, df[axe], label=f"Filtered at {CUTOFF_HZ} Hz")
    axes[i].set_ylabel(f"{axe} (N·m)")
    axes[i].legend()
    axes[i].grid(True)

axes[-1].set_xlabel("Elapsed time (s)")
fig.suptitle("Raw vs filtered torques")
plt.tight_layout()

# ============================================================
# PLOT 4: TCP LINEAR VELOCITIES — 125 Hz
# ============================================================

if all(c in df_robot.columns for c in linear_velocities):

    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)

    for i, axe in enumerate(linear_velocities):
        axes[i].plot(temps_robot, df_robot[axe], label=axe)
        axes[i].set_ylabel(f"{axe} (m/s)")
        axes[i].legend()
        axes[i].grid(True)

    axes[-1].set_xlabel("Elapsed time (s)")
    fig.suptitle("TCP linear velocities — 125 Hz")
    plt.tight_layout()

# ============================================================
# PLOT 5: TCP ANGULAR VELOCITIES — 125 Hz
# ============================================================

fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)

for i, axe in enumerate(angular_velocities):
    axes[i].plot(temps_robot, df_robot[axe], label=axe)
    axes[i].set_ylabel(f"{axe} (rad/s)")
    axes[i].legend()
    axes[i].grid(True)

axes[-1].set_xlabel("Elapsed time (s)")
fig.suptitle("TCP angular velocities — 125 Hz")
plt.tight_layout()

# ============================================================
# PLOT 6: TCP ANGULAR ACCELERATIONS — 125 Hz
# ============================================================

fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)

for i, axe in enumerate(["Arx", "Ary", "Arz"]):
    axes[i].plot(temps_robot, df_robot[axe], label=axe)
    axes[i].set_ylabel(f"{axe} (rad/s²)")
    axes[i].legend()
    axes[i].grid(True)

axes[-1].set_xlabel("Elapsed time (s)")
fig.suptitle(f"TCP angular accelerations — {WINDOW_SIZE}-sample window")
plt.tight_layout()


# ============================================================
# DISPLAY
# ============================================================

plt.show()
