# ======================================================================
# RETOS/sumas_aleatorias_en_bucle.py  ->  Sumas aleatorias en bucle
# Suma dos números aleatorios varias veces por segundo sin parar,
# mostrando la hora de cada suma. Se detiene con Ctrl+C.
# ======================================================================

"""Suma dos números aleatorios 10 veces por segundo, de forma indefinida.

Para detenerlo, pulsa Ctrl+C.
"""

import random
import time
from datetime import datetime

SUMAS_POR_SEGUNDO = 10
INTERVALO_SEGUNDOS = 1 / SUMAS_POR_SEGUNDO  # 0.1 s entre cada suma
MINIMO = 1
MAXIMO = 100


def main():
    print(f"Sumando dos números aleatorios {SUMAS_POR_SEGUNDO} veces por segundo (Ctrl+C para salir)\n")
    contador = 0
    try:
        while True:
            contador += 1
            a = random.randint(MINIMO, MAXIMO)
            b = random.randint(MINIMO, MAXIMO)
            hora = datetime.now().strftime("%H:%M:%S.%f")[:-3]
            print(f"[{hora}] #{contador}: {a} + {b} = {a + b}")
            time.sleep(INTERVALO_SEGUNDOS)
    except KeyboardInterrupt:
        print(f"\nPrograma detenido tras {contador} sumas.")


if __name__ == "__main__":
    main()
