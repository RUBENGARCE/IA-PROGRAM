# ======================================================================
# P1/piedra_papel_tijera_v1_completo.py  ->  Piedra, papel o tijera (VERSIÓN 1: la más completa)
# Con funciones (decidir_ganador, pedir_jugada, main), menú numérico 1-2-3,
# partidas ilimitadas y marcador final. Se sale con Ctrl+C.
# ======================================================================

"""
Tarea PIA01 - Juego de Piedra, Papel o Tijera
IABD - Programación de Inteligencia Artificial
UT01 - Introducción a la programación de Inteligencia Artificial
"""
# (Lo de arriba entre comillas triples es un "docstring": un texto que describe el archivo)

import random                       # librería de Python para elegir cosas al azar (la jugada del ordenador)

# 1. Constantes
piedra = "piedra"                   # guardamos el texto "piedra" en una variable para no escribirlo a mano cada vez
papel = "papel"                     # lo mismo para "papel"
tijeras = "tijera"                  # lo mismo para "tijera"
OPCIONES = {                        # diccionario: relaciona la tecla que pulsa el usuario con la jugada
# Tarea PIA01 · Piedra, Papel o Tijera · Página 1
    "1": piedra,                    # si escribe "1" -> piedra
    "2": papel,                     # si escribe "2" -> papel
    "3": tijeras,                   # si escribe "3" -> tijera
}                                   # fin del diccionario


def decidir_ganador(user_action, computer_action):   # función que recibe la jugada del usuario y la del ordenador
    """Compara las dos jugadas e imprime el resultado de la ronda.
    Devuelve 'usuario', 'ordenador' o 'empate'."""
    if user_action == computer_action:                # si las dos jugadas son iguales...
        print(f"Ambos habéis elegido {user_action}. ¡Empate!")  # ...avisamos de que es empate
        return "empate"                               # y devolvemos "empate" (la función termina aquí)
    if user_action == piedra:                         # si el usuario sacó piedra...
        if computer_action == tijeras:                # ...y el ordenador tijera
            print("La piedra rompe la tijera. ¡Ganaste!")  # gana el usuario
            return "usuario"                          # devolvemos quién ganó
        else:                                         # si no, el ordenador sacó papel
            print("El papel envuelve la piedra. Perdiste.")  # pierde el usuario
            return "ordenador"                        # devolvemos que ganó el ordenador
    elif user_action == papel:                        # si el usuario sacó papel...
        if computer_action == piedra:                 # ...y el ordenador piedra
            print("El papel envuelve la piedra. ¡Ganaste!")  # gana el usuario
            return "usuario"                          # devolvemos quién ganó
        else:                                         # si no, el ordenador sacó tijera
            print("La tijera corta el papel. Perdiste.")  # pierde el usuario
            return "ordenador"                        # devolvemos que ganó el ordenador
    elif user_action == tijeras:                      # si el usuario sacó tijera...
        if computer_action == papel:                  # ...y el ordenador papel
            print("La tijera corta el papel. ¡Ganaste!")  # gana el usuario
            return "usuario"                          # devolvemos quién ganó
        else:                                         # si no, el ordenador sacó piedra
            print("La piedra rompe la tijera. Perdiste.")  # pierde el usuario
            return "ordenador"                        # devolvemos que ganó el ordenador


def pedir_jugada():                                   # función que pregunta al usuario qué juega
    """Pide la jugada al usuario hasta que introduzca una opción válida."""
    while True:                                       # bucle infinito: se repite hasta que haya un "return"
        eleccion = input("\nElige: 1) piedra  2) papel  3) tijera  -> ").strip()  # lee lo que escribe y quita espacios sobrantes
        if eleccion in OPCIONES:                      # si lo que escribió es "1", "2" o "3"...
            return OPCIONES[eleccion]                 # ...devolvemos la jugada correspondiente y salimos del bucle
        print("Opción no válida. Introduce 1, 2 o 3.")  # si no, avisamos y el bucle vuelve a preguntar


def main():                                           # función principal: aquí se organiza todo el juego
    print("=== PIEDRA, PAPEL O TIJERA ===")           # título del juego
    print("(Pulsa Ctrl + C para salir)")              # explicamos cómo salir
    victorias = derrotas = empates = 0                # tres contadores que empiezan en 0
    try:                                              # "intenta" ejecutar esto; si pasa algo especial, salta al except
        while True:                                   # bucle infinito: una ronda tras otra
            user_action = pedir_jugada()              # preguntamos la jugada al usuario
            computer_action = random.choice([piedra, papel, tijeras])  # el ordenador elige una al azar
            print(f"Tú: {user_action} | Ordenador: {computer_action}")  # mostramos las dos jugadas
            resultado = decidir_ganador(user_action, computer_action)   # vemos quién gana la ronda
            if resultado == "usuario":                # si ganó el usuario...
                victorias += 1                        # ...sumamos 1 a victorias
            elif resultado == "ordenador":            # si ganó el ordenador...
                derrotas += 1                         # ...sumamos 1 a derrotas
            else:                                     # si no, fue empate...
                empates += 1                          # ...sumamos 1 a empates
    except (KeyboardInterrupt, EOFError):             # Ctrl+C (KeyboardInterrupt) o fin de entrada (EOFError) cortan el bucle
        print("\n\n--- Fin de la partida ---")        # avisamos de que termina
        print(f"Victorias: {victorias} | Derrotas: {derrotas} | Empates: {empates}")  # mostramos el marcador final


# Punto de entrada
if __name__ == "__main__":                            # solo es cierto si ejecutas ESTE archivo directamente (no si lo importas)
    main()                                            # arranca el juego
