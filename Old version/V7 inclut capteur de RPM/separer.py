"""Découpe l'application UR5 (un seul fichier) en plusieurs modules.

Usage :  python separer.py mon_script.py
Résultat : un nouveau dossier ur5_app/ (l'original n'est pas modifié).
"""

import ast
import shutil
import sys
from pathlib import Path

# Variables modifiées pendant l'exécution : accédées par config.NOM
MUTABLES = {
    "R_LC_TO_TCP",
    "AERO_STEP",
    "AERO_START",
    "AERO_STOP",
    "V_VENT",
    "RHO",
    "S_REF",
    "C_REF",
    "B_REF",
}

# module : (description, classes et fonctions qu'il contient)
PLAN = {
    "config": ("Constantes et paramètres (réseau, vitesses, points, avion).", ""),
    "maths": (
        "Cinématique du UR5 et conversions de rotations.",
        "dh_transform ur5_joint_positions rotvec_to_matrix matrix_to_rotvec "
        "rotation_matrix_to_euler_xyz elementary_rotation",
    ),
    "calibration": (
        "Estimation des biais, de la gravité et du centre de masse.",
        "skew estimer_biais_et_gravite",
    ),
    "loadcell": (
        "Communication avec la loadcell M8128 et filtrage.",
        "decode_loadcell_reading LoadcellWorker low_pass_filter",
    ),
    "robot_workers": (
        "Threads de communication RTDE avec le UR5.",
        "ConnectWorker RTDEReceiveWorker ActionWorker",
    ),
    "sequences": (
        "Séquences automatiques : inertie, aéro et calibration.",
        "points_balayage InertiaMesure AeroMesure LoadcellTare",
    ),
    "ui/header": ("Bandeau d'état de la connexion.", "HeaderBar"),
    "ui/connection_page": ("Page Connexion.", "ConnectionPage"),
    "ui/jog_page": ("Page Jog.", "JogPage"),
    "ui/teach_tcp_page": ("Page Teach TCP.", "TeachTCPPage"),
    "ui/loadcell_page": ("Page Loadcell.", "LoadcellPage"),
    "ui/trajectory_page": ("Page Trajectory.", "SuiviTrajectoire"),
    "ui/analyse_page": ("Page Processing.", "AnalyseThread PageAnalyse"),
    "ui/main_window": (
        "Fenêtre principale : relie les pages et les threads.",
        "MainWindow",
    ),
    "main": ("Point d'entrée : python main.py", "main"),
}


def main(chemin):
    source = Path(chemin).read_text(encoding="utf-8-sig")
    arbre = ast.parse(source)
    lignes = source.encode("utf-8").split(b"\n")

    # 1) NOM -> config.NOM (de droite à gauche pour garder les positions valides)
    positions = [
        (n.lineno, n.col_offset)
        for n in ast.walk(arbre)
        if isinstance(n, ast.Name) and n.id in MUTABLES
    ]
    globales = [n.lineno for n in ast.walk(arbre) if isinstance(n, ast.Global)]

    # 2) Où va chaque définition
    destination = {nom: mod for mod, (_, noms) in PLAN.items() for nom in noms.split()}
    imports, blocs, origine = {}, {m: [] for m in PLAN}, {}
    fin_precedente = 0
    segments = []
    for noeud in arbre.body:
        debut, fin_precedente = fin_precedente, noeud.end_lineno
        if isinstance(noeud, (ast.Import, ast.ImportFrom)):
            for a in noeud.names:
                seul = (
                    ast.Import(names=[a])
                    if isinstance(noeud, ast.Import)
                    else ast.ImportFrom(module=noeud.module, names=[a], level=0)
                )
                imports[a.asname or a.name.split(".")[0]] = ast.unparse(seul)
        elif isinstance(noeud, (ast.FunctionDef, ast.ClassDef)):
            if noeud.name not in destination:
                sys.exit(f"Ajoute « {noeud.name} » dans PLAN, puis relance.")
            segments.append((destination[noeud.name], debut, noeud.end_lineno))
            origine[noeud.name] = destination[noeud.name]
        elif isinstance(noeud, (ast.Assign, ast.AnnAssign)):
            segments.append(("config", debut, noeud.end_lineno))
            cibles = noeud.targets if isinstance(noeud, ast.Assign) else [noeud.target]
            for c in cibles:
                for n in ast.walk(c):
                    if isinstance(n, ast.Name):
                        origine[n.id] = "config"

    for ligne, col in sorted(positions, reverse=True):
        # dans config.py les noms restent tels quels
        if any(m != "config" and d < ligne <= f for m, d, f in segments):
            texte = lignes[ligne - 1]
            lignes[ligne - 1] = texte[:col] + b"config." + texte[col:]
    for ligne in globales:
        lignes[ligne - 1] = b""

    for module, debut, fin in segments:
        morceau = b"\n".join(lignes[debut:fin]).decode("utf-8").replace("\r", "")
        # retire les import placés au milieu du fichier
        morceau = "\n".join(
            l for l in morceau.split("\n") if not l.startswith(("import ", "from "))
        )
        blocs[module].append(morceau.strip("\n"))

    # 3) Écriture, avec seulement les imports nécessaires
    sortie = Path("ur5_app")
    if sortie.exists():
        sys.exit("Le dossier ur5_app existe déjà : renomme-le d'abord.")
    (sortie / "ui").mkdir(parents=True)
    (sortie / "ui" / "__init__.py").write_text("", encoding="utf-8")

    for module, (description, _) in PLAN.items():
        corps = "\n\n\n".join(blocs[module])
        utilises = {n.id for n in ast.walk(ast.parse(corps)) if isinstance(n, ast.Name)}
        entete = {imports[n] for n in utilises if n in imports and n != "root"}
        for nom in utilises:
            ou = origine.get(nom)
            if ou and ou != module and nom not in MUTABLES:
                entete.add(f"from {ou.replace('/', '.')} import {nom}")
        if "config" in utilises:
            entete.add("import config")
        if module == "main":
            corps += '\n\n\nif __name__ == "__main__":\n    main()'
        texte = (
            f'"""{description}"""\n\n'
            + "\n".join(sorted(entete))
            + "\n\n\n"
            + corps
            + "\n"
        )
        compile(texte, module, "exec")
        (sortie / f"{module}.py").write_text(texte, encoding="utf-8")

    for nom in ("analyses.py", "calibration_dialog.py"):
        fichier = Path(chemin).parent / nom
        if fichier.exists():
            shutil.copy(fichier, sortie / nom)
        else:
            print(f"À copier toi-même dans ur5_app/ : {nom}")
    print("Terminé. Lance : cd ur5_app && python main.py")


if __name__ == "__main__":
    path = "C:\\Users\\admin\\OneDrive - USherbrooke\\Documents\\python\\src\\UR-5 UI V6.py"
    main(path)
