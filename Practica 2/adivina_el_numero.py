# ======================================================================
# P2/adivina_el_numero.py  ->  Juego de adivinar el número
# El ordenador piensa un número del 1 al 20 y tienes 5 intentos;
# te dice 'más alto' o 'más bajo'. Permite jugar varias partidas.
# ======================================================================

# Adivina el número
import random                                         # librería para generar el número secreto al azar

MINIMO = 1                                            # número más pequeño posible
MAXIMO = 20                                           # número más grande posible
INTENTOS = 5                                          # cuántas oportunidades tiene el jugador


def pedir_numero():                                   # función que pide un número válido al usuario
    while True:                                       # se repite hasta que escriba algo correcto
        texto = input("Tu número: ")                  # lee lo que escribe (siempre llega como texto)
        if texto.isdigit() and MINIMO <= int(texto) <= MAXIMO:  # ¿son solo cifras y está entre 1 y 20?
            return int(texto)                         # sí: lo convertimos a número entero y lo devolvemos
        print(f"Escribe un número entre {MINIMO} y {MAXIMO}")  # no: avisamos y se vuelve a preguntar


def jugar():                                          # función que juega UNA partida completa
    secreto = random.randint(MINIMO, MAXIMO)          # el ordenador "piensa" un número entre 1 y 20 (ambos incluidos)
    print(f"\nHe pensado un número entre {MINIMO} y {MAXIMO}. Tienes {INTENTOS} intentos.")  # explicamos las reglas

    for intento in range(1, INTENTOS + 1):            # repite 5 veces; "intento" vale 1, 2, 3, 4 y 5
        numero = pedir_numero()                       # pedimos un número al jugador

        if numero == secreto:                         # si acierta...
            print(f"¡Correcto! Lo has adivinado en {intento} intento(s).")  # ...le felicitamos
            return                                    # y salimos de la función (fin de la partida)
        elif numero < secreto:                        # si su número es menor que el secreto...
            print("Más alto")                         # ...le decimos que pruebe más alto
        else:                                         # si es mayor...
            print("Más bajo")                         # ...le decimos que pruebe más bajo

    print(f"Te has quedado sin intentos. Era el {secreto}.")  # si acaba el for sin acertar, revelamos el número


def main():                                           # función principal
    print("=== ADIVINA EL NÚMERO ===")                # título
    while True:                                       # permite jugar varias partidas seguidas
        jugar()                                       # juega una partida
        seguir = input("\nPulsa X para salir o Enter para jugar otra vez: ").lower()  # ¿otra partida?
        if seguir == "x":                             # si pulsa X...
            break                                     # ...salimos del bucle
    print("¡Hasta la próxima!")                       # despedida


if __name__ == "__main__":                            # solo se cumple si ejecutas este archivo directamente
    main()                                            # arranca el juego
