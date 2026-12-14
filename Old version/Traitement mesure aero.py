import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation

# ============================================================
# CONFIGURATION  (mesures statiques sur paliers)
# ============================================================

fichier = r"C:\Users\admin\OneDrive - USherbrooke\Documents\python\Data\Mesure roulis\Test 2\test 2.csv"

FS_LOADCELL = 1000  # Hz
CUTOFF_HZ = 5  # passe-bas loadcell (Hz)

# ---------- Soufflerie ----------
V_VENT = 8.8  # m/s ; ignorée si le CSV contient une colonne "V_vent"
RHO = 1.20  # kg/m³

# ---------- Avion ----------
S_REF = 0.11025  # surface alaire (m²)   <-- À RENSEIGNER
C_REF = 0.1613  # corde moyenne (m)     <-- À RENSEIGNER
B_REF = 0.70  # envergure (m)         <-- À RENSEIGNER

# Axes de l'avion (x = nez, y = aile droite, z = bas) écrits dans le repère TCP :
# chaque COLONNE est un axe de l'avion exprimé dans le TCP. Doit être une rotation propre (det = +1).
# Nez le long de -Y_TCP. Il reste à choisir quel axe du TCP est l'aile droite :
#   Option A : aile droite = +X_TCP, bas = +Z_TCP  -> [[0,1,0],[-1,0,0],[0,0,1]]
#   Option B : aile droite = +Z_TCP, bas = -X_TCP  -> [[0,0,-1],[-1,0,0],[0,1,0]]
# Contrôle : "Axe du balayage, repère avion" doit afficher [0, ±1, 0] pour un balayage en tangage.
#   [0, 0, ±1] -> c'est du lacet : essayer l'autre option ;  [±1, 0, 0] -> c'est du roulis.
# Si le tangage sort avec le mauvais signe, inverser les colonnes y et z de la matrice.
AXES_AVION_DANS_TCP = np.array(
    [
        [0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ]
)

# Pose de référence = avion à plat, nez face au vent (α = β = tangage = roulis = lacet = 0).
# C'est CETTE pose qui définit le zéro des angles, quel que soit le zéro du TCP.
ROTVEC_REF = [0, 0, 0]

# La loadcell (déjà tarée, repère base) lit directement la charge aéro.
SIGNE_AERO = +1.0

# ---------- Paliers ----------
T_DEBUT_ANALYSE = (
    0.0  # s : ignore le début du fichier (ex. déplacement vers la pose de départ)
)
SEUIL_OMEGA = 0.01  # rad/s : robot considéré immobile en dessous
SEUIL_VITESSE = 0.002  # m/s
DUREE_MIN_PALIER = 0.5  # s
T_STABILISATION = 0.5  # s ignorées au début de chaque palier (délai entre mesures)

# ---------- Modèle statique ----------
REG_CANDIDATS = ["1", "alpha", "beta", "phi"]  # ajouter "alpha2" pour une courbure en α

COEFFS = ["CX", "CY", "CZ", "Cl", "Cm", "Cn"]


# ============================================================
# OUTILS
# ============================================================


def low_pass_filter(data, cutoff=CUTOFF_HZ, fs=FS_LOADCELL):
    sos = butter(3, cutoff, btype="low", fs=fs, output="sos")
    return sosfiltfilt(sos, data, axis=0)


def base_vers_tcp(R_bt, v):
    """v_tcp = R^T · v_base pour N vecteurs."""
    return np.einsum("nji,nj->ni", R_bt, v)


AXES = np.asarray(AXES_AVION_DANS_TCP, dtype=float)
if not (np.allclose(AXES.T @ AXES, np.eye(3)) and np.isclose(np.linalg.det(AXES), 1.0)):
    raise ValueError(
        "AXES_AVION_DANS_TCP doit être orthonormée avec un déterminant de +1."
    )

# ============================================================
# CHARGEMENT ET FILTRAGE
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
position_columns = ["X", "Y", "Z"]
orientation_columns = ["Rx", "Ry", "Rz"]
robot_columns = (
    linear_velocities + angular_velocities + position_columns + orientation_columns
)

required = ["timestamp"] + channels + robot_columns
missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f"Colonnes manquantes dans le CSV : {missing}")

for c in channels + robot_columns + (["V_vent"] if "V_vent" in df.columns else []):
    df[c] = pd.to_numeric(df[c], errors="coerce")

timestamp = pd.to_numeric(df["timestamp"], errors="raise")
temps_complet = (timestamp.to_numpy(dtype=np.float64) - float(timestamp.iloc[0])) * 1e-9
if not np.all(np.isfinite(temps_complet)) or not np.all(np.diff(temps_complet) > 0):
    raise ValueError(
        "Les timestamps doivent être finis, strictement croissants et uniques."
    )

# Sauvegarder les mesures brutes avant le filtrage
channels_brut = df[channels].copy()

valid = df[channels].notna().all(axis=1).to_numpy()
if valid.sum() < 10:
    raise ValueError("Pas assez de mesures valides pour filtrer la loadcell.")

filtered = low_pass_filter(df.loc[valid, channels].to_numpy(dtype=np.float64))
for i, c in enumerate(channels):
    df.loc[valid, c] = filtered[:, i]

# Lignes où les données robot sont mises à jour
robot_data = df[robot_columns].to_numpy(dtype=np.float64)
changement = np.zeros(len(df), dtype=bool)
changement[0] = True
changement[1:] = np.any(robot_data[1:] != robot_data[:-1], axis=1)
indices_robot = np.flatnonzero(changement)

t = temps_complet[indices_robot]
dfr = df.iloc[indices_robot].copy().reset_index(drop=True)
print(f"Lignes robot : {len(dfr)}  |  durée : {t[-1]:.1f} s")

R_bt = Rotation.from_rotvec(
    np.array(dfr[orientation_columns], dtype=np.float64)
).as_matrix()
F_tcp_all = SIGNE_AERO * base_vers_tcp(
    R_bt, dfr[["Fx", "Fy", "Fz"]].to_numpy(dtype=np.float64)
)
T_tcp_all = SIGNE_AERO * base_vers_tcp(
    R_bt, dfr[["Tx", "Ty", "Tz"]].to_numpy(dtype=np.float64)
)
V_all = (
    dfr["V_vent"].to_numpy(dtype=np.float64)
    if "V_vent" in dfr.columns
    else np.full(len(dfr), V_VENT)
)

# ============================================================
# DÉTECTION DES PALIERS
# ============================================================

calme = (
    (
        np.linalg.norm(dfr[angular_velocities].to_numpy(dtype=np.float64), axis=1)
        < SEUIL_OMEGA
    )
    & (
        np.linalg.norm(dfr[linear_velocities].to_numpy(dtype=np.float64), axis=1)
        < SEUIL_VITESSE
    )
    & (t >= T_DEBUT_ANALYSE)
)
bornes = np.flatnonzero(np.diff(np.r_[False, calme, False].astype(int)))
debuts, fins = bornes[::2], bornes[1::2]  # fin exclue

P = []
for dd, ff in zip(debuts, fins):
    if t[ff - 1] - t[dd] < DUREE_MIN_PALIER:
        continue
    sel = np.arange(dd, ff)
    sel = sel[t[sel] >= t[dd] + T_STABILISATION]
    if len(sel) < 10:
        continue
    P.append(dict(sel=sel, R=Rotation.from_matrix(R_bt[sel]).mean().as_matrix()))

if not P:
    raise ValueError(
        "Aucun palier détecté : ajuster SEUIL_OMEGA / SEUIL_VITESSE / DUREE_MIN_PALIER."
    )

R_pal = Rotation.from_matrix(np.array([p["R"] for p in P]))

# ============================================================
# POSE DE RÉFÉRENCE (zéro des angles)
# ============================================================
R_ref = Rotation.from_rotvec(np.asarray(ROTVEC_REF, dtype=float)).as_matrix()


# ============================================================
# CALCUL PAR PALIER
# ============================================================

lignes = []
for k, p in enumerate(P):
    sel, R_i = p["sel"], p["R"]

    F_ser, T_ser = F_tcp_all[sel], T_tcp_all[sel]
    F_tcp_m, T_tcp_m = F_ser.mean(axis=0), T_ser.mean(
        axis=0
    )  # charges brutes, repère TCP

    F_use, T_use = F_tcp_m.copy(), T_tcp_m.copy()
    ecart_off = np.nan

    # repère avion
    F_av, T_av = F_use @ AXES, T_use @ AXES
    F_std, T_std = (F_ser @ AXES).std(axis=0), (T_ser @ AXES).std(axis=0)

    # Relative orientation in aircraft axes
    R_rel = AXES.T @ R_ref.T @ R_i @ AXES

    # Aerodynamic angles
    alpha = np.arctan2(R_rel[0, 2], R_rel[0, 0])
    beta = np.arcsin(np.clip(R_rel[0, 1], -1, 1))

    # Reference orientation without aerodynamic roll
    ca, sa = np.cos(alpha), np.sin(alpha)
    cb, sb = np.cos(beta), np.sin(beta)

    Rz_minus_beta = np.array([[cb, sb, 0], [-sb, cb, 0], [0, 0, 1]])

    Ry_alpha = np.array([[ca, 0, sa], [0, 1, 0], [-sa, 0, ca]])

    R0 = Rz_minus_beta @ Ry_alpha

    # Aerodynamic roll angle
    R_phi = R_rel @ R0.T
    phi = np.arctan2(R_phi[2, 1], R_phi[1, 1])

    # Euler angles (kept for diagnostics)
    lacet, tangage, roulis = Rotation.from_matrix(R_rel).as_euler("ZYX")

    V = float(np.mean(V_all[sel]))
    qS = 0.5 * RHO * V**2 * S_REF
    dims = np.array([qS, qS, qS, qS * B_REF, qS * C_REF, qS * B_REF])
    charges = np.r_[F_av, T_av]
    stds = np.r_[F_std, T_std]
    c = charges / dims
    c_std = stds / dims
    CX, CY, CZ = c[:3]
    ca, sa, cb, sb = np.cos(alpha), np.sin(alpha), np.cos(beta), np.sin(beta)

    rv = Rotation.from_matrix(R_i).as_rotvec()
    ligne = dict(
        t_debut=t[sel[0]],
        n=len(sel),
        tangage_deg=np.degrees(tangage),
        roulis_deg=np.degrees(roulis),
        lacet_deg=np.degrees(lacet),
        alpha_deg=np.degrees(alpha),
        beta_deg=np.degrees(beta),
        phi_deg=np.degrees(phi),
        V=V,
        CL=CX * sa - CZ * ca,
        CD=-(CX * ca * cb + CY * sb + CZ * sa * cb),
        CYw=-CX * ca * sb + CY * cb - CZ * sa * sb,
        ecart_sans_vent_deg=ecart_off,
        rvx=rv[0],
        rvy=rv[1],
        rvz=rv[2],
        Fx_tcp=F_tcp_m[0],
        Fy_tcp=F_tcp_m[1],
        Fz_tcp=F_tcp_m[2],
        Tx_tcp=T_tcp_m[0],
        Ty_tcp=T_tcp_m[1],
        Tz_tcp=T_tcp_m[2],
    )
    for nom, val, sd in zip(COEFFS, c, c_std):
        ligne[nom] = val
        ligne[nom + "_std"] = sd
    lignes.append(ligne)

paliers = pd.DataFrame(lignes)

print(f"\n{len(paliers)} palier(s) détecté(s) :")
cols = [
    "t_debut",
    "n",
    "tangage_deg",
    "roulis_deg",
    "lacet_deg",
    "alpha_deg",
    "beta_deg",
    "phi_deg",
    "CL",
    "CD",
    "CYw",
    "Cl",
    "Cm",
    "Cn",
]
print(paliers[cols].to_string(float_format=lambda x: f"{x: .4f}"))

# ---------- Diagnostic : quel est le mouvement du balayage ? ----------
spans = {n: np.ptp(paliers[n + "_deg"]) for n in ["tangage", "roulis", "lacet"]}
print(
    "\nAmplitude des angles sur les paliers (°) :",
    {k: round(v, 1) for k, v in spans.items()},
)
print("Balayage principal :", max(spans, key=spans.get))
if len(P) >= 2:
    rv_rel = np.array([Rotation.from_matrix(R_ref.T @ p["R"]).as_rotvec() for p in P])
    axe_tcp = np.linalg.svd(rv_rel, full_matrices=False)[2][0]
    print("Axe du balayage, repère TCP   :", np.round(axe_tcp, 3))
    print(
        "Axe du balayage, repère avion :",
        np.round(AXES.T @ axe_tcp, 3),
        "(x = roulis, y = tangage, z = lacet)",
    )

# ============================================================
# MATRICE AÉRO STATIQUE (moindres carrés sur les paliers)
# ============================================================

a_p = np.radians(paliers["alpha_deg"].to_numpy())
b_p = np.radians(paliers["beta_deg"].to_numpy())
p_p = np.radians(paliers["phi_deg"].to_numpy())
dispo = {
    "1": np.ones_like(a_p),
    "alpha": a_p,
    "beta": b_p,
    "phi": p_p,
    "alpha2": a_p**2,
}

noms = [n for n in REG_CANDIDATS if n == "1" or np.std(dispo[n]) > np.radians(0.05)]
A = np.column_stack([dispo[n] for n in noms])
Y = paliers[COEFFS].to_numpy()

if len(paliers) < len(noms) + 1:
    print(
        f"\nAttention : {len(paliers)} paliers pour {len(noms)} paramètres -> ajustement exact."
    )

theta, _, rang, _ = np.linalg.lstsq(A, Y, rcond=None)
res = Y - A @ theta
dof = max(len(A) - A.shape[1], 1)
ss_tot = np.sum((Y - Y.mean(axis=0)) ** 2, axis=0)
r2 = 1 - np.sum(res**2, axis=0) / np.where(ss_tot > 0, ss_tot, np.nan)
std_err = np.sqrt(
    np.outer(np.diag(np.linalg.pinv(A.T @ A)), np.sum(res**2, axis=0) / dof)
)

M = pd.DataFrame(theta.T, index=COEFFS, columns=noms)
E = pd.DataFrame(std_err.T, index=COEFFS, columns=noms)

print("\n========== MATRICE AÉRO STATIQUE ==========")
print(f"Régresseurs : {noms}   Rang : {rang}/{len(noms)}")
print("Coefficients (dérivées par radian ; colonne '1' = valeur à α = β = 0) :")
print(M.to_string(float_format=lambda x: f"{x: .4f}"))
print("Incertitude (1 sigma) :")
print(E.to_string(float_format=lambda x: f"{x: .4f}"))
print("R² :", dict(zip(COEFFS, np.round(r2, 3))))


# ============================================================
# PLOTS
# ============================================================

# English labels for the angle channel names
LABELS_ANGLES = {
    "tangage": "pitch",
    "roulis": "roll",
    "lacet": "yaw",
    "alpha": "alpha",
    "beta": "beta",
    "phi": "phi",
}

# ---------- 1. Original angles plot ----------
fig, ax = plt.subplots(figsize=(12, 4))

for nom in ["tangage", "roulis", "lacet", "alpha", "beta", "phi"]:
    ax.plot(paliers[nom + "_deg"].to_numpy(), "o-", ms=3, label=LABELS_ANGLES[nom])

ax.set_xlabel("Step number")
ax.set_ylabel("Angle (°)")
ax.set_title("Aircraft angles over the steps (0 = reference pose)")
ax.legend()
ax.grid(True)
plt.tight_layout()


# ---------- 2. Original coefficients plot ----------
variables_aero = ["alpha_deg", "beta_deg", "phi_deg"]
var = max(variables_aero, key=lambda x: np.ptp(paliers[x].to_numpy()))

ordre = np.argsort(paliers[var].to_numpy())
tri = paliers.iloc[ordre]
Y_modele = A @ theta

fig, axes = plt.subplots(2, 3, figsize=(14, 7))

for ax, nom in zip(axes.ravel(), COEFFS):
    i = COEFFS.index(nom)

    ax.errorbar(
        tri[var],
        tri[nom],
        yerr=tri[nom + "_std"],
        fmt="o",
        capsize=3,
        label="Measurement",
    )

    ax.plot(
        tri[var],
        Y_modele[ordre, i],
        "--",
        label="Linear regression",
    )

    ax.set_xlabel(var.replace("_deg", " (°)"))
    ax.set_ylabel(nom)
    ax.legend()
    ax.grid(True)

fig.suptitle("Static aerodynamic coefficients")
plt.tight_layout()


# ---------- 3. New plot: coefficients as a function of alpha ----------
# We select the steps where beta is close to zero.
# The regression is evaluated with beta = 0.

masque_alpha = (np.abs(paliers["beta_deg"].to_numpy()) < 1.0) & (
    np.abs(paliers["phi_deg"].to_numpy()) < 1.0
)
alpha_rad = np.radians(paliers.loc[masque_alpha, "alpha_deg"].to_numpy())

if masque_alpha.sum() >= 2:
    alpha_ligne_deg = np.linspace(
        paliers.loc[masque_alpha, "alpha_deg"].min(),
        paliers.loc[masque_alpha, "alpha_deg"].max(),
        200,
    )
    alpha_ligne_rad = np.radians(alpha_ligne_deg)

    fig, axes = plt.subplots(2, 3, figsize=(14, 7))

    for ax, nom in zip(axes.ravel(), COEFFS):
        i = COEFFS.index(nom)

        ax.errorbar(
            paliers.loc[masque_alpha, "alpha_deg"],
            paliers.loc[masque_alpha, nom],
            yerr=paliers.loc[masque_alpha, nom + "_std"],
            fmt="o",
            capsize=3,
            label="Measurements (|beta| & |phi| <= 2°) ",
        )

        # Model: coefficient = intercept + alpha_slope * alpha
        intercept = theta[noms.index("1"), i] if "1" in noms else 0.0
        pente_alpha = theta[noms.index("alpha"), i] if "alpha" in noms else 0.0

        modele_alpha = intercept + pente_alpha * alpha_ligne_rad

        ax.plot(
            alpha_ligne_deg,
            modele_alpha,
            "--",
            label="Regression (beta = 0)",
        )

        ax.set_xlabel("Alpha (°)")
        ax.set_ylabel(nom)
        ax.legend()
        ax.grid(True)

    fig.suptitle("Aerodynamic coefficients as a function of alpha")
    plt.tight_layout()
else:
    print(
        "\nNot enough steps with |beta| <= 2° "
        "to plot the coefficients as a function of alpha."
    )


# ---------- 4. New plot: coefficients as a function of beta ----------
# We select the steps where alpha is close to zero.
# The regression is evaluated with alpha = 0.

masque_beta = (np.abs(paliers["alpha_deg"].to_numpy()) < 1.0) & (
    np.abs(paliers["phi_deg"].to_numpy()) < 1.0
)
beta_rad = np.radians(paliers.loc[masque_beta, "beta_deg"].to_numpy())

if masque_beta.sum() >= 2:
    beta_ligne_deg = np.linspace(
        paliers.loc[masque_beta, "beta_deg"].min(),
        paliers.loc[masque_beta, "beta_deg"].max(),
        200,
    )
    beta_ligne_rad = np.radians(beta_ligne_deg)

    fig, axes = plt.subplots(2, 3, figsize=(14, 7))

    for ax, nom in zip(axes.ravel(), COEFFS):
        i = COEFFS.index(nom)

        ax.errorbar(
            paliers.loc[masque_beta, "beta_deg"],
            paliers.loc[masque_beta, nom],
            yerr=paliers.loc[masque_beta, nom + "_std"],
            fmt="o",
            capsize=3,
            label="Measurements (|alpha| & |phi| <= 2°)",
        )

        # Model: coefficient = intercept + beta_slope * beta
        intercept = theta[noms.index("1"), i] if "1" in noms else 0.0
        pente_beta = theta[noms.index("beta"), i] if "beta" in noms else 0.0

        modele_beta = intercept + pente_beta * beta_ligne_rad

        ax.plot(
            beta_ligne_deg,
            modele_beta,
            "--",
            label="Regression (alpha = 0)",
        )

        ax.set_xlabel("Beta (°)")
        ax.set_ylabel(nom)
        ax.legend()
        ax.grid(True)

    fig.suptitle("Aerodynamic coefficients as a function of beta")
    plt.tight_layout()
else:
    print(
        "\nNot enough steps with |alpha| <= 2° "
        "to plot the coefficients as a function of beta."
    )

# ---------- 5. Coefficients as a function of phi ----------
# Select steps where alpha and beta are close to zero.
# The regression is evaluated with alpha = beta = 0.

masque_phi = (np.abs(paliers["alpha_deg"].to_numpy()) < 1.0) & (
    np.abs(paliers["beta_deg"].to_numpy()) < 1.0
)

phi_rad = np.radians(paliers.loc[masque_phi, "phi_deg"].to_numpy())

if masque_phi.sum() >= 2:

    phi_ligne_deg = np.linspace(
        paliers.loc[masque_phi, "phi_deg"].min(),
        paliers.loc[masque_phi, "phi_deg"].max(),
        200,
    )

    phi_ligne_rad = np.radians(phi_ligne_deg)

    fig, axes = plt.subplots(2, 3, figsize=(14, 7))

    for ax, nom in zip(axes.ravel(), COEFFS):

        i = COEFFS.index(nom)

        ax.errorbar(
            paliers.loc[masque_phi, "phi_deg"],
            paliers.loc[masque_phi, nom],
            yerr=paliers.loc[masque_phi, nom + "_std"],
            fmt="o",
            capsize=3,
            label="Measurements (|alpha|, |beta| <= 2°)",
        )

        # Model: coefficient = intercept + phi_slope * phi
        intercept = theta[noms.index("1"), i] if "1" in noms else 0.0
        pente_phi = theta[noms.index("phi"), i] if "phi" in noms else 0.0

        modele_phi = intercept + pente_phi * phi_ligne_rad

        ax.plot(phi_ligne_deg, modele_phi, "--", label="Regression (alpha = beta = 0)")

        ax.set_xlabel("Phi (°)")
        ax.set_ylabel(nom)
        ax.legend()
        ax.grid(True)

    fig.suptitle("Aerodynamic coefficients as a function of phi")
    plt.tight_layout()

else:
    print(
        "\nNot enough steps with |alpha| <= 2° "
        "and |beta| <= 2° to plot coefficients as a function of phi."
    )
# ---------- 6. Original CL(CD) polar ----------
if var == "alpha_deg":
    plt.figure("Polar", figsize=(6, 5))
    plt.plot(tri["CD"], tri["CL"], "o-")
    plt.xlabel("CD")
    plt.ylabel("CL")
    plt.title("CL(CD) polar")
    plt.grid(True)


# ---------- 7. Table of regression coefficients ----------
# The alpha and beta slopes are in rad^-1.
# The "1" column is the value estimated at alpha = beta = 0.

fig, ax = plt.subplots(figsize=(10, 4.5))
ax.axis("off")

tableau = []
for nom in COEFFS:
    ligne_table = [nom]

    for param in noms:
        valeur = M.loc[nom, param]
        incertitude = E.loc[nom, param]
        ligne_table.append(f"{valeur:.4f} ± {incertitude:.4f}")

    ligne_table.append(f"{r2[COEFFS.index(nom)]:.3f}")
    tableau.append(ligne_table)

entetes = (
    ["Coefficient"]
    + ["Intercept" if param == "1" else f"Slope {param} (rad⁻¹)" for param in noms]
    + ["R²"]
)

tab = ax.table(
    cellText=tableau,
    colLabels=entetes,
    loc="center",
    cellLoc="center",
)

tab.auto_set_font_size(False)
tab.set_fontsize(9)
tab.scale(1.15, 1.6)

ax.set_title(
    "Linear regression results (± 1 sigma uncertainty)",
    pad=20,
)


# ---------- Plot: raw vs filtered load cell ----------

fig, axes = plt.subplots(3, 2, figsize=(15, 10), sharex=True)

for ax, nom in zip(axes.ravel(), channels):
    ax.plot(
        temps_complet,
        channels_brut[nom].to_numpy(),
        label="Raw",
        alpha=0.55,
        linewidth=0.8,
    )

    ax.plot(
        temps_complet,
        df[nom].to_numpy(),
        label="Filtered (Butterworth)",
        linewidth=1.0,
    )

    ax.set_ylabel(f"{nom} ({'N' if nom.startswith('F') else 'N·m'})")
    ax.set_title(nom)
    ax.legend()
    ax.grid(True)

for ax in axes[-1, :]:
    ax.set_xlabel("Time (s)")

fig.suptitle("Load cell: raw vs filtered measurements", fontsize=14)
plt.tight_layout()

# ---------- CD and CL as a function of alpha ----------

masque_alpha = np.logical_and(
    np.abs(paliers["beta_deg"].to_numpy()) < 0.5,
    np.abs(paliers["phi_deg"].to_numpy()) < 0.5,
)
alpha_rad = np.radians(paliers.loc[masque_alpha, "alpha_deg"].to_numpy())
tri_alpha = paliers.loc[masque_alpha]

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# CD = f(alpha)
axes[0].plot(
    tri_alpha["alpha_deg"],
    tri_alpha["CD"],
    "o",
    label="Measurements",
)
axes[0].set_xlabel("Angle of attack alpha (°)")
axes[0].set_ylabel("Drag coefficient CD")
axes[0].set_title("CD as a function of alpha")
axes[0].grid(True)
axes[0].legend()

# CL = f(alpha)
axes[1].plot(
    tri_alpha["alpha_deg"],
    tri_alpha["CL"],
    "o",
    label="Measurements",
)
axes[1].set_xlabel("Angle of attack alpha (°)")
axes[1].set_ylabel("Lift coefficient CL")
axes[1].set_title("CL as a function of alpha")
axes[1].grid(True)
axes[1].legend()

plt.tight_layout()

plt.tight_layout()
plt.show()
