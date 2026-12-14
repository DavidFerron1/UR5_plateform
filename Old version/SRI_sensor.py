from socket import *
import struct
import numpy as np


# ============================================================
# CALIBRATION DU CAPTEUR SRI M8128
# ============================================================

Ex = [
    5.012264,
    5.012264,
    5.012264,
    5.012264,
    5.012264,
    5.012264
]

AmpZero = [
    32846.000000,
    32711.000000,
    32838.000000,
    32862.000000,
    32757.000000,
    32837.000000
]

Gain = [
    123.767562,
    123.713668,
    123.653037,
    123.737246,
    123.750720,
    123.629458
]

Decoupled = np.array([
    [0.599355, 0.857297, 0.008628, 123.554476, 1.472792, -124.840125],
    [3.072252, -142.374254, -0.660497, 72.106101, 1.273655, 70.840278],
    [414.722036, -4.445533, 413.279384, -3.364040, 411.545367, -2.807879],
    [-0.115987, -0.044253, -3.292908, 0.050730, 2.963563, -0.009766],
    [3.776915, 0.038207, -2.005137, 0.140784, -1.757471, 0.008970],
    [-0.028952, 1.252525, -0.001470, 1.092244, -0.007079, 1.020931]
])


# ============================================================
# CONFIGURATION TCP/IP
# ============================================================

HOST = '192.168.0.108'
PORT = 4008
BUFSIZ = 38


# ============================================================
# CONNEXION
# ============================================================

tcpClientSock = socket(AF_INET, SOCK_STREAM)

print(f"Connexion au capteur SRI {HOST}:{PORT}...")

try:
    tcpClientSock.connect((HOST, PORT))
    print("Connexion réussie !")

except Exception as e:
    print("Erreur de connexion au capteur :")
    print(e)
    exit()


# ============================================================
# LECTURE
# ============================================================

try:

    while True:

        # Demande une mesure
        tcpClientSock.send(b'AT+GOD\r\n')

        # Réception
        data_raw = tcpClientSock.recv(BUFSIZ)

        if not data_raw:
            print("Aucune donnée reçue.")
            break

        # Vérification de la taille
        if len(data_raw) < 18:
            print(f"Données insuffisantes reçues : {len(data_raw)} octets")
            continue

        # Extraction des 6 valeurs ADC
        AD_Count = struct.unpack('>HHHHHH', data_raw[6:18])

        # ====================================================
        # CONVERSION ADC
        # ====================================================

        data_ft = np.zeros(6)

        for i in range(6):
            data_ft[i] = (
                1000
                * (AD_Count[i] - AmpZero[i])
                / 65535
                * 5
                / Gain[i]
                / Ex[i]
            )

        # ====================================================
        # DÉCOUPLAGE
        # ====================================================

        FT = Decoupled @ data_ft

        # ====================================================
        # FORCES
        # ====================================================

        Fx = FT[0]
        Fy = FT[1]
        Fz = FT[2]

        # ====================================================
        # COUPLES
        # ====================================================

        Tx = FT[3]
        Ty = FT[4]
        Tz = FT[5]

        # ====================================================
        # AFFICHAGE
        # ====================================================

        print(
            f"Fx: {Fx:8.3f} N   "
            f"Fy: {Fy:8.3f} N   "
            f"Fz: {Fz:8.3f} N   "
            f"Tx: {Tx:8.3f} Nm   "
            f"Ty: {Ty:8.3f} Nm   "
            f"Tz: {Tz:8.3f} Nm"
        )


except KeyboardInterrupt:

    print("\nArrêt du programme...")


except Exception as e:

    print("\nErreur pendant la communication :")
    print(e)


finally:

    tcpClientSock.close()
    print("Connexion fermée.")