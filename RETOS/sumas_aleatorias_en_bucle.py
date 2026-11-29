# ======================================================================
# RETOS/sumas_aleatorias_en_bucle.py  ->  Sumas aleatorias en bucle
# Suma dos números aleatorios varias veces por segundo sin parar,
# mostrando la hora de cada suma. Se detiene con Ctrl+C.
# ======================================================================

"""Suma dos números aleatorios 10 veces por segundo, de forma indefinida.

Para detenerlo, pulsa Ctrl+C.
"""

import random                                         # para generar números al azar
import time                                           # para hacer pausas entre sumas
from datetime import datetime                         # para saber la fecha y hora actuales

SUMAS_POR_SEGUNDO = 10                                # cuántas sumas queremos hacer cada segundo
INTERVALO_SEGUNDOS = 1 / SUMAS_POR_SEGUNDO            # 0.1 s entre cada suma
MINIMO = 1                                            # número aleatorio más pequeño
MAXIMO = 100                                          # número aleatorio más grande


def main():                                           # función principal
    print(f"Sumando dos números aleatorios {SUMAS_POR_SEGUNDO} veces por segundo (Ctrl+C para salir)\n")  # explicación inicial
    contador = 0                                      # cuenta cuántas sumas llevamos
    try:                                              # intentamos ejecutar el bucle; Ctrl+C saltará al except
        while True:                                   # bucle infinito
            contador += 1                             # una suma más
            a = random.randint(MINIMO, MAXIMO)        # primer número al azar entre 1 y 100
            b = random.randint(MINIMO, MAXIMO)        # segundo número al azar entre 1 y 100
            hora = datetime.now().strftime("%H:%M:%S.%f")[:-3]  # hora actual como texto (horas:min:seg.microseg) y quitamos los 3 últimos dígitos -> milisegundos
            print(f"[{hora}] #{contador}: {a} + {b} = {a + b}")  # mostramos la hora, el número de suma y el resultado
            time.sleep(INTERVALO_SEGUNDOS)            # esperamos 0.1 segundos antes de la siguiente
    except KeyboardInterrupt:                         # cuando el usuario pulsa Ctrl+C...
        print(f"\nPrograma detenido tras {contador} sumas.")  # ...mostramos cuántas sumas se hicieron


if __name__ == "__main__":                            # solo se cumple si ejecutas este archivo directamente
    main()                                            # arranca el programa
