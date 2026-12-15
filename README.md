# Plateforme de mesures robotisée : UR5 en soufflerie

Interface Python (PyQt6) pour piloter un robot **UR5** et acquérir les efforts d'une **loadcell** 6 axes lors d'essais en soufflerie. Le logiciel permet de :

- contrôler le robot via RTDE (`ur_rtde`) : connexion, jog, suivi de trajectoire ;
- lire la loadcell en direct et compenser la gravité selon l'orientation ;
- mesurer l'inertie et le centre de masse d'un objet ;
- réaliser des mesures de tangage, de lacet et de roulis en soufflerie et calculer les coefficients aérodynamiques ;
- enregistrer les mesures en CSV et les traiter dans la page *Processing*.

## Table des matières

1. [Consignes de sécurité](#consignes-de-sécurité)
2. [Installation du logiciel](#installation-du-logiciel)
3. [Guide de démarrage de la plateforme](#guide-de-démarrage-de-la-plateforme)
4. [Prise de mesures](#prise-de-mesures)
5. [Mise à jour et désinstallation](#mise-à-jour-et-désinstallation)
6. [Dépannage](#dépannage)

---

## Consignes de sécurité

- Repérer le **bouton d'arrêt d'urgence** avant la mise en marche et le garder à portée de main.
- **Superviser le robot en continu** dès qu'il est sous tension.
- Rester **hors de portée du bras** pendant ses mouvements.
- Garder la **soufflerie arrêtée** pendant le démarrage, la calibration et l'installation du modèle.
- Le modèle ne doit **jamais toucher le robot**. Suivre chaque mouvement et être prêt à appuyer sur l'arrêt d'urgence.

---

## Installation du logiciel

### Prérequis

- Windows, macOS ou Linux
- [**uv**](https://docs.astral.sh/uv/) (gestionnaire Python). Il télécharge lui-même la bonne version de Python et crée l'environnement : il n'est pas nécessaire d'installer Python au préalable.

### 1. Installer uv

**Windows (PowerShell)** :

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

**macOS / Linux** :

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Fermer puis rouvrir le terminal, puis vérifier :

```bash
uv --version
```

### 2. Récupérer le fichier `.whl`

sur la page GitHub du dépôt, cliquer sur le fichier `ur5_plateform-0.1.0-py3-none-any.whl`, puis sur **Download raw file**.

> Ne pas renommer le fichier.

### 3. Installer le programme

Depuis le dossier qui contient le `.whl` ouvrir un terminal et exécuter la commande suivante :

```bash
uv tool install ./ur5_plateform-0.1.0-py3-none-any.whl
```

uv crée un environnement isolé et installe toutes les dépendances.

### 4. Lancer le programme

```bash
uv run --python 3.12 ur5-plateform
```

Si la commande n'est pas reconnue, exécuter une fois `uv tool update-shell`, puis rouvrir le terminal.

**Alternative sans installation permanente** (environnement temporaire) :

```bash
uvx --from ./ur5_plateform-0.1.0-py3-none-any.whl <NOM_DE_LA_COMMANDE>
```

---

## Guide de démarrage de la plateforme

Suivre ces étapes dans l'ordre à chaque session.

### 1. Configurer l'adresse IP de l'ordinateur

L'ordinateur doit être sur le même sous-réseau que le robot et la loadcell (`192.168.88.xx`).

| Paramètre | Valeur |
|-----------|--------|
| Adresse IP de l'ordinateur | `192.168.88.xx` |
| Masque de sous-réseau | `255.255.255.0` |
| Adresse IP du robot UR5 | `192.168.88.24` |
| Adresse IP de la loadcell | `192.168.88.108` |

Sous Windows :
1. Ouvrir le **Panneau de configuration**.
2. Aller dans **Réseau et Internet**, puis **Centre Réseau et partage**.
3. Cliquer sur la connexion **Ethernet**.
4. Ouvrir les propriétés du **protocole Internet version 4 (TCP/IPv4)** et saisir l'adresse IP ci-dessus et modifier le masque de sous-réseau.
5. Enregistrer les modifications.

   Voir tutoriel pour modifier l'adresse IP de votre ordinateur : [Modifier Adresse IP](https://support.sasktel.com/app/answers/detail/a_id/26465/~/setting-up-static-ip-in-windows-10-and-11 )

### 2. Branchement

- Vérifier que le **robot**, le **commutateur (switch) Ethernet** et la **loadcell** sont branchés au mur.
- Brancher l'**ordinateur au commutateur** avec l'adaptateur USB-C ou USB, dans un port haute vitesse permettant **1 Gbit/s**.

### 3. Démarrage du UR5

1. Appuyer sur le bouton d'alimentation du teach pendant et attendre la fin de l'allumage.
2. Appuyer sur le bouton en bas à gauche de l'écran, puis terminer l'initialisation du robot.
3. Dans un terminal, vérifier la communication :

   ```bash
   ping 192.168.88.24
   ```

   Si le robot répond, la connexion réseau fonctionne. Sinon, vérifier l'adresse IP de l'ordinateur et les câbles.
### 3.1. Mettre le robot en mode Remote s'il ne l'est pas déjà
 
Tant que le robot n'est pas en mode **Remote Control**, l'application ne peut pas le piloter : la connexion échoue ou les commandes de mouvement sont refusées.
 
1. Sur le teach pendant, ouvrir le menu (☰, en haut à droite) puis **Paramètres** → **Système** → **Remote Control**, et cliquer sur **Activer** (à faire une seule fois, l'option reste activée).
2. Revenir à l'écran principal, puis cliquer sur l'**icône de profil en haut à droite** et choisir **Remote Control** (au lieu de *Local*).
3. Vérifier que l'indicateur en haut à droite affiche bien **Remote Control** avant de lancer l'application.

Voir tutoriel au besoin : [UR5 Remote Control](https://robodk.com/doc/fr/Robots-Universal-Robots-Comment-autoriser-contr%C3%B4le-distance-URe.html)
   <img width="616" height="296" alt="image" src="https://github.com/user-attachments/assets/c6eb2c83-4176-40e3-ae30-de83c2ad9738" />

Une fois le robot en mode Remote :
 
- le robot n'est plus pilotable depuis le teach pendant (onglet de déplacement et lancement de programmes désactivés) : tout passe par l'application ;
- le **bouton d'arrêt d'urgence reste actif** et doit toujours rester à portée de main ;
- pour reprendre la main depuis le teach pendant, repasser en mode **Local** via la même icône.
 
### 4. Lancer l'application

1. Lancer l'application (voir [Lancer le programme](#4-lancer-le-programme)).
2. Dans la page de connexion, appuyer sur <kbd>Connexion</kbd>. Si la connexion réussit, la page **Jog** s'affiche.
3. Ouvrir la page **Loadcell** et se connecter avec le bouton <kbd>Login</kbd>.

### 5. Calibration à vide

Le robot bouge pendant la calibration. Le modèle ne doit **pas** être installé, et la zone autour du bras doit être dégagée.

1. Dans la page **Loadcell**, appuyer sur <kbd>Calibrer</kbd>.
2. Surveiller le robot jusqu'au message demandant d'installer le modèle.

### 6. Calibration avec le modèle
   **Attention**, le modèle ne doit jamais toucher le robot. Suivre chaque mouvement et être prêt à appuyer sur l'arrêt d'urgence.
1. S'assurer que le robot est **immobile** avant de s'en approcher.
2. Fixer le modèle sur le robot à l'aide du **support de caméra**, nez vers la soufflerie.
3. Vérifier que le modèle est bien serré, puis s'éloigner du robot.
4. Lancer la séquence de calibration avec le modèle.

   Voici à quoi devrait ressembler l'interface une fois calibré :
<img width="958" height="539" alt="Capture d’écran 2026-12-11 100705" src="https://github.com/user-attachments/assets/371d8f05-00bc-4970-abfb-21c681e996a3" />

---

## Prise de mesures

Une fois la calibration terminée, le système est prêt pour les mesures : inertie, tangage, lacet et roulis.

### Enregistrement des données
Avant chaque prise de mesures, il est important d'enregistrer les données :
1. Appuyer sur <kbd>Enregistrer CSV</kbd>, en bas à gauche de l'écran.
2. Choisir un dossier et nommer le fichier.
3. Une fois terminé avec les mesures, rappuyer sur le bouton en bas à gauche pour arrêter l'enregistrement

Pour les **mesures d'inertie**, il est important de cocher la case High Hz measurement avant de faire la prise de mesure.

Pour la **mesures des coefficient aérodynamique**, il est important de démarrer la soufflerie à la vitesse désirée avant d'enregistrer les données.


### Mesure d'inertie

#### Conditions de départ

- Le guide de démarrage a été suivi **en entier**.
- L'objet mesuré est celui qui a servi à la calibration. La rotation se fait autour du **centre de gravité (CoG) calculé pendant cette calibration**. Si l'objet ou sa fixation change, **refaire la calibration**.
- La soufflerie est arrêtée.
- La zone autour du bras est dégagée et l'arrêt d'urgence est à portée de main.

#### Étape 1 : vérifier la trajectoire à basse vitesse

1. Appuyer sur le bouton <kbd>Inertie</kbd>.
2. Entrer une vitesse angulaire de **0,1 rad/s** et une accélération angulaire de **0,1 rad/s²**.
3. Lancer la mesure et surveiller **toute** la trajectoire. Ni le robot ni le modèle ne doivent entrer en contact. En cas de risque de contact, appuyer sur l'arrêt d'urgence.

Ne passer à l'étape suivante que si la trajectoire complète s'est déroulée sans problème.

#### Étape 2 : prise de mesure

1. Appuyer sur **Enregistrer CSV**, en bas à gauche de l'écran.
2. Choisir un dossier et nommer le fichier.
3. Cocher la case **Mesures haute fréquence**.
4. Appuyer sur <kbd>Inertie</kbd> et entrer une vitesse et une accélération angulaires plus élevées (**entre 1 et 3 rad/s**). Les augmenter progressivement au besoin si l'inertie n'est pas bien détectée.
5. Surveiller le robot et le modèle pendant toute la mesure.
6. Une fois la mesure terminée, **arrêter l'enregistrement**.

#### Étape 3 : traitement

Le fichier CSV enregistré peut être traité dans la page **Processing**.
1. Ouvrir la page Processing.
2. Sélectionner le fichier enregistrés avec le bouton <kbd>Parcourir...</kbd> en haut à droite.
3. Appuyer sur le bouton <kbd>Analyse d'inertie</kbd>.
4. Les données serons enregistrées dans le même dossier que le fichier sélectionné.

#### Étape 4 : Interprétation des résultats 



### Mesures de tangage, de lacet et de roulis



> Procédure à compléter.

---

## Mise à jour et désinstallation

**Mise à jour** : télécharger la nouvelle version du `.whl`, puis :

```bash
uv tool install --force ./ur5_plateform-<NOUVELLE_VERSION>-py3-none-any.whl
```

**Désinstallation** :

```bash
uv tool uninstall ur5_plateform
```

---

## Dépannage

| Problème | Piste de solution |
|----------|-------------------|
| `The wheel filename ... is invalid` | Le fichier `.whl` a été renommé ou mal téléchargé. Retélécharger le fichier d'origine sans modifier son nom. |
| `uv` introuvable | Rouvrir le terminal après l'installation. |
| Commande introuvable après installation | `uv tool update-shell`, puis rouvrir le terminal. |
| Le `ping` vers le robot échoue | Vérifier le câble, l'IP de l'ordinateur (`192.168.88.15`), le port 1 Gbit/s du commutateur et que le robot a fini son initialisation. |
| Impossible de se connecter au robot | Vérifier que le robot est initialisé et en mode de contrôle à distance. |
| Aucune donnée de la loadcell | Vérifier l'alimentation, le câble et le bouton **Login** de la page Loadcell. |
| Inertie mal détectée | Augmenter progressivement la vitesse et l'accélération angulaires (entre 1 et 3 rad/s). |

---

## Auteur

David Ferron, stagiaire en génie robotique, 3IT, Université de Sherbrooke.
