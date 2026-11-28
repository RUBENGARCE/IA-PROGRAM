"""Suma dos números aleatorios cada 5 segundos, de forma indefinida.

Para detenerlo, pulsa Ctrl+C.
"""

import random
import time
from datetime import datetime

INTERVALO_SEGUNDOS = 5
MINIMO = 1
MAXIMO = 100


def main():
    print(f"Sumando dos números aleatorios cada {INTERVALO_SEGUNDOS} segundos (Ctrl+C para salir)\n")
    contador = 0
    try:
        while True:
            contador += 1
            a = random.randint(MINIMO, MAXIMO)
            b = random.randint(MINIMO, MAXIMO)
            hora = datetime.now().strftime("%H:%M:%S")
            print(f"[{hora}] #{contador}: {a} + {b} = {a + b}")
            time.sleep(INTERVALO_SEGUNDOS)
    except KeyboardInterrupt:
        print(f"\nPrograma detenido tras {contador} sumas.")


if __name__ == "__main__":
    main()
