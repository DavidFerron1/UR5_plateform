import sys
import csv
from PyQt6.QtWidgets import (
    QApplication,
    QWidget,
    QVBoxLayout,
    QPushButton,
    QLabel,
    QMessageBox,
    QFileDialog,
)
from PyQt6.QtCore import QThread, Signal, Slot, Qt
from ur_rtde import rtde_control

# --- CONFIGURATION DU ROBOT ---
ROBOT_IP = "192.168.1.100"  # À remplacer par l'IP de votre robot UR


class RobotWorker(QThread):
    """Thread secondaire pour exécuter les mouvements du robot sans figer l'interface Qt."""

    status_signal = Signal(str, str)  # Envoie (texte du statut, couleur en CSS)
    finished_signal = Signal(bool, str)  # Envoie (succès True/False, message de fin)

    def __init__(self, chemin_fichier):
        super().__init__()
        self.chemin_fichier = chemin_fichier

    def charger_points_csv(self):
        points = []
        with open(self.chemin_fichier, mode="r", encoding="utf-8") as fichier:
            lecteur_csv = csv.reader(fichier)
            next(lecteur_csv, None)  # Ignorer l'en-tête (X, Y, Z...)
            for ligne in lecteur_csv:
                if len(ligne) == 6:
                    points.append([float(valeur) for valeur in ligne])
        return points

    def run(self):
        try:
            points_cartesiens = self.charger_points_csv()
            if not points_cartesiens:
                self.finished_signal.emit(
                    False, "Le fichier CSV ne contient aucun point valide."
                )
                return

            self.status_signal.emit("🤖 Connexion et déplacement en cours...", "orange")

            # Connexion au robot via RTDE
            rtde_c = rtde_control.RTDEControlInterface(ROBOT_IP)

            speed = 0.5  # rad/s
            acceleration = 0.8  # rad/s²

            # Exécution point par point en mode Joint (moveJ)
            for pose in points_cartesiens:
                rtde_c.moveJ(pose, speed, acceleration, asynchronous=False)

            rtde_c.disconnect()
            self.finished_signal.emit(
                True, "Le robot a terminé son parcours avec succès !"
            )

        except Exception as e:
            self.finished_signal.emit(False, f"Erreur d'exécution du robot :\n{str(e)}")


class URTrajectoryApp(QWidget):
    """Fenêtre principale de l'application Qt."""

    def __init__(self):
        super().__init__()
        self.init_ui()
        self.worker = None

    def init_ui(self):
        self.setWindowTitle("Contrôle de Trajectoire UR - RTDE")
        self.resize(450, 220)

        # Layout Principal
        layout = QVBoxLayout()
        layout.setSpacing(15)
        layout.setContentsMargins(20, 20, 20, 20)

        # Titre
        self.label_titre = QLabel("Suivi de Trajectoire Cartésienne (moveJ)")
        self.label_titre.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.label_titre.setStyleSheet("font-size: 14px; font-weight: bold;")
        layout.addWidget(self.label_titre)

        # Bouton d'ouverture de fichier
        self.bouton_parcourir = QPushButton("📂 Ouvrir un fichier CSV et lancer")
        self.bouton_parcourir.setStyleSheet("padding: 8px; font-size: 12px;")
        self.bouton_parcourir.clicked.connect(self.ouvrir_explorateur)
        layout.addWidget(self.bouton_parcourir)

        # Label Fichier Sélectionné
        self.label_fichier = QLabel("Aucun fichier sélectionné")
        self.label_fichier.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.label_fichier.setStyleSheet("color: gray; font-style: italic;")
        layout.addWidget(self.label_fichier)

        # Statut du robot
        self.label_statut = QLabel("Robot en attente")
        self.label_statut.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.label_statut.setStyleSheet(
            "color: blue; font-weight: bold; font-size: 12px;"
        )
        layout.addWidget(self.label_statut)

        self.setLayout(layout)

    def ouvrir_explorateur(self):
        # Utilisation du QFileDialog natif de Qt
        chemin_fichier, _ = QFileDialog.getOpenFileName(
            self,
            "Sélectionnez le fichier de trajectoire CSV",
            "",
            "Fichiers CSV (*.csv);;Tous les fichiers (*)",
        )

        if chemin_fichier:
            nom_fichier = chemin_fichier.split("/")[-1]
            self.label_fichier.setText(f"Fichier : {nom_fichier}")

            # Verrouiller l'interface pendant l'exécution
            self.bouton_parcourir.setEnabled(False)

            # Instanciation et lancement du QThread
            self.worker = RobotWorker(chemin_fichier)
            self.worker.status_signal.connect(self.mettre_a_jour_statut)
            self.worker.finished_signal.connect(self.trajectoire_terminee)
            self.worker.start()

    @Slot(str, str)
    def mettre_a_jour_statut(self, texte, couleur):
        self.label_statut.setText(texte)
        self.label_statut.setStyleSheet(
            f"color: {couleur}; font-weight: bold; font-size: 12px;"
        )

    @Slot(bool, str)
    def trajectoire_terminee(self, succes, message):
        # Réactiver l'interface
        self.bouton_parcourir.setEnabled(True)

        if succes:
            self.mettre_a_jour_statut("🏁 Trajectoire terminée !", "green")
            QMessageBox.information(self, "Succès", message)
        else:
            self.mettre_a_jour_statut("❌ Erreur", "red")
            QMessageBox.critical(self, "Erreur Robot", message)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    fenetre = URTrajectoryApp()
    fenetre.show()
    sys.exit(app.exec())
