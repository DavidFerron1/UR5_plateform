# UR5 Platform

Application de contrôle du robot UR5 et d'acquisition de données pour les mesures aérodynamiques et les analyses d'inertie.

## 1. Prérequis

Le seul logiciel à installer manuellement est **uv**. Il permet de gérer Python, les dépendances et l'environnement d'exécution du projet.

### Installation de uv

Ouvrir PowerShell et exécuter :

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Fermer et rouvrir PowerShell après l'installation.

Vérifier que uv est correctement installé :

```powershell
uv --version
```

**Aucune installation manuelle de Python n'est nécessaire.** uv téléchargera automatiquement Python 3.12 lorsque requis.

## 2. Télécharger le projet

Télécharger le fichier `.whl` fourni avec le projet dans python UV project.

Exemple :

```text
ur5_plateform-0.1.0-py3-none-any.whl
```

Placer le fichier dans un dossier de travail, par exemple :

```text
C:\UR5-Platform\
    ur5_plateform-0.1.0-py3-none-any.whl
```

## 3. Installer le projet

Se déplacer dans le dossier contenant le fichier `.whl` :

```powershell
cd C:\UR5-Platform
```

Installer le package et ses dépendances :

```powershell
uv pip install --python 3.12 ur5_plateform-0.1.0-py3-none-any.whl
```

Les bibliothèques nécessaires au fonctionnement de l'application seront installées automatiquement.

## 5. Lancer l'application

Une fois l'installation terminée, exécuter :

```powershell
uv run python src/ur5_plateform/main.py
```

L'interface graphique de contrôle du UR5 devrait alors s'ouvrir.

**Note :** Cette procédure est prévue pour Windows et Python 3.12. Une connexion Internet est nécessaire lors de la première installation afin de télécharger Python et les dépendances. L'ordinateur doit également avoir accès au réseau du robot UR5 pour permettre le contrôle et l'acquisition de données.
