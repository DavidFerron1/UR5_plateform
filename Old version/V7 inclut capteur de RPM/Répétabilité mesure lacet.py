import pandas as pd
import matplotlib.pyplot as plt
import tkinter as tk
from tkinter import filedialog
import os

# Sélection des fichiers
root = tk.Tk()
root.withdraw()

files = filedialog.askopenfilenames(
    title="Sélectionner les fichiers CSV à comparer",
    filetypes=[("Fichiers CSV", "*.csv")],
)

if not files:
    print("Aucun fichier sélectionné.")
    exit()

# Angle utilisé pour l'analyse
angle_column = "beta_deg"

# Coefficients à analyser
plots = [
    ("CL", r"$C_L$", "Coefficient de portance"),
    ("CD", r"$C_D$", "Coefficient de traînée"),
    ("Cm", r"$C_m$", "Coefficient de moment"),
    ("CX", r"$C_X$", "Coefficient de force X"),
    ("CZ", r"$C_Z$", "Coefficient de force Z"),
    ("CY", r"$C_Y$", "Coefficient de force Y"),
    ("Cn", r"$C_n$", "Coefficient de moment de lacet"),
    ("Cl", r"$C_l$", "Coefficient de moment de roulis"),
]

datasets = []

# Lecture des fichiers
for file in files:
    df = pd.read_csv(file)
    df.columns = df.columns.str.strip()

    label = os.path.splitext(os.path.basename(file))[0]

    required_columns = [angle_column] + [p[0] for p in plots]

    missing = [col for col in required_columns if col not in df.columns]

    if missing:
        print(f"Colonnes manquantes dans {label}: {missing}")
        continue

    df[required_columns] = df[required_columns].apply(pd.to_numeric, errors="coerce")

    df = df.dropna(subset=required_columns)
    df = df.sort_values(angle_column)

    datasets.append((label, df))

if not datasets:
    print("Aucun fichier valide.")
    exit()

# Combinaison des données de tous les essais
all_data = []

for label, df in datasets:
    df = df.copy()
    df["Essai"] = label
    all_data.append(df)

all_data = pd.concat(all_data, ignore_index=True)

# Arrondissement des angles pour uniformiser les mesures
all_data[angle_column] = all_data[angle_column].round(2)

# Calcul de la moyenne et de l'écart-type entre les essais
statistics = (
    all_data.groupby(angle_column)
    .agg(
        **{f"{coefficient}_mean": (coefficient, "mean") for coefficient, _, _ in plots},
        **{f"{coefficient}_std": (coefficient, "std") for coefficient, _, _ in plots},
    )
    .reset_index()
)

statistics = statistics.sort_values(angle_column)

# Graphiques
for coefficient, ylabel, description in plots:

    plt.figure(figsize=(10, 6))

    # Courbes individuelles
    for label, df in datasets:
        plt.plot(
            df[angle_column],
            df[coefficient],
            linestyle="--",
            linewidth=1,
            alpha=0.3,
            label=label,
        )

    # Zone représentant ±1 écart-type
    plt.fill_between(
        statistics[angle_column],
        statistics[f"{coefficient}_mean"] - statistics[f"{coefficient}_std"],
        statistics[f"{coefficient}_mean"] + statistics[f"{coefficient}_std"],
        color="gray",
        alpha=0.25,
        label="±1 standard deviation",
    )

    # Calcul de l'écart-type moyen
    std_mean = statistics[f"{coefficient}_std"].mean()

    # Affichage de l'écart-type moyen dans le graphique
    plt.text(
        0.02,
        0.98,
        f"Average standard deviation = {std_mean:.5f}",
        transform=plt.gca().transAxes,
        verticalalignment="top",
        horizontalalignment="left",
        bbox=dict(facecolor="white", alpha=0.8),
    )

    plt.xlabel(r"$\beta$ (deg)", fontsize=12)
    plt.ylabel(ylabel, fontsize=12)

    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()

plt.show()
