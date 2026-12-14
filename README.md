# Robot UR5 en soufflerie : interface de mesure

Interface Python (PyQt6) pour piloter un robot **UR5** et acquérir les efforts d'une **loadcell SRI** 6 axes lors d'essais en soufflerie. Le logiciel permet de :

- contrôler le robot via RTDE (`ur_rtde`) : connexion, jog, suivi de trajectoire ;
- lire la loadcell en direct et compenser la gravité selon l'orientation ;
- mesurer la matrice d'inertie et le centre de masse d'un objet ;
- réaliser des balayages d'orientation en soufflerie et calculer les coefficients aérodynamiques (CX, CY, CZ, Cl, Cm, Cn, CL, CD) ;
- afficher les résultats sous forme de graphiques.

---

## ⚠️ Consignes de sécurité (à lire avant de lancer)

- **Une personne doit superviser le robot en continu** pendant toute opération. Ne jamais le laisser fonctionner sans surveillance.
- Garder la main sur l'**arrêt d'urgence** du teach pendant (UR) en tout temps.
- La vitesse du robot est limitée à **250 mm/s**. Ne pas modifier cette limite sans validation.
- Dégager la zone autour du robot et de la soufflerie avant chaque séquence : personne dans le rayon d'action du bras.
- Vérifier que l'objet (avion, maquette) est **solidement fixé** au bout de la loadcell (visserie serrée, Loctite bleu si nécessaire).
- Faire un premier essai à basse vitesse pour valider la trajectoire avant toute mesure à pleine vitesse.
- Ne jamais démarrer la soufflerie tant que la trajectoire du robot n'a pas été validée à vide.

---

## Prérequis

### Matériel

- Robot UR5, **External Control** / contrôle à distance activé
- Loadcell SRI (connexion TCP/IP directe)
- Ordinateur relié au robot et à la loadcell par un **switch Ethernet**
- Soufflerie

### Logiciel

- Windows, macOS ou Linux
- [**uv**](https://docs.astral.sh/uv/) (gestionnaire Python). Il télécharge lui-même la bonne version de Python et crée l'environnement : il n'est pas nécessaire d'installer Python au préalable.

### Réseau

Configurer l'ordinateur sur le même sous-réseau que les appareils, par exemple `192.168.88.xx`. Vérifier avec un `ping` que le robot et la loadcell répondent.

| Appareil  | Adresse IP                | Port |
|-----------|---------------------------|------|
| UR5       | `192.168.88.24` *(à adapter)* | 30004 (RTDE) |
| Loadcell  | `<IP_LOADCELL>`           | 4008 |

> Adapter ces valeurs à votre installation.

---

## Installation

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

sur la page GitHub du dépôt, ouvrir le dossier UV python project contenant le fichier `<NOM_DU_PAQUET>-<VERSION>-py3-none-any.whl`, cliquer dessus, puis sur **Download raw file**.


### 3. Installer le programme

Depuis le dossier contenant le `.whl` :

```bash
uv tool install ./ur5_plateform-0.1.0-py3-none-any-py3-none-any.whl
```

uv crée un environnement isolé et installe toutes les dépendances (PyQt6, ur_rtde, numpy, scipy, pyqtgraph, etc.).

---

## Lancer le programme

```bash
<uv run --python 3.12 ur5-plateform>
```

Si la commande n'est pas reconnue, exécuter une fois `uv tool update-shell`, puis rouvrir le terminal.

**Alternative sans installation permanente** (environnement temporaire) :

```bash
uvx --from ./<NOM_DU_PAQUET>-<VERSION>-py3-none-any.whl <NOM_DE_LA_COMMANDE>
```

---

## Utilisation rapide

1. **Connexion** : entrer l'IP du robot et se connecter (RTDE).
2. **Loadcell** : connecter la capteur, vérifier les valeurs à vide.
3. **Calibration** : lancer la compensation de gravité (sans objet, puis avec l'objet fixé).
4. **Mesure** : choisir le type de mesure (inertie ou aérodynamique), régler les paramètres (délai entre les mesures, plage d'angle, nombre d'intervalles) et démarrer.
5. **Analyse** : charger le CSV obtenu dans la page d'analyse pour générer les graphiques.

> Compléter cette section avec les noms exacts des pages et boutons de l'interface.

---

## Mise à jour

Télécharger la nouvelle version du `.whl`, puis :

```bash
uv tool install --force ./<NOM_DU_PAQUET>-<NOUVELLE_VERSION>-py3-none-any.whl
```

## Désinstallation

```bash
uv tool uninstall <NOM_DU_PAQUET>
```

---

## Dépannage

| Problème | Piste de solution |
|----------|-------------------|
| `uv` introuvable | Rouvrir le terminal après l'installation |
| Commande introuvable après installation | `uv tool update-shell`, puis rouvrir le terminal |
| Impossible de se connecter au robot | Vérifier le câble, l'IP de l'ordinateur (même sous-réseau), le `ping`, et que le robot est en mode distant |
| Erreur RTDE « End of file » | Redémarrer le programme et se reconnecter |
| Aucune donnée de la loadcell | Vérifier l'IP, le port et que le capteur est sous tension |

---

## Auteur

`<David Ferron>`, stagiaire en génie robotique, 3IT, Université de Sherbrooke.

## Licence

`<À préciser>`
