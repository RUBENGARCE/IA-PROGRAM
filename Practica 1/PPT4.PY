# Tarea PIA01 - Piedra, Papel o Tijera
import random                                         # librería para elegir al azar la jugada del ordenador

# Constantes
piedra = "piedra"                                     # texto de la jugada piedra
papel = "papel"                                       # texto de la jugada papel
tijeras = "tijera"                                    # texto de la jugada tijera

# CORRECCIÓN: el código de abajo usaba ROCK, PAPER y SCISSORS, que no estaban definidos
# (el programa fallaba con NameError). Los creamos como "alias" de las constantes de arriba.
ROCK = piedra                                         # ROCK (inglés) significa lo mismo que piedra
PAPER = papel                                         # PAPER (inglés) significa lo mismo que papel
SCISSORS = tijeras                                    # SCISSORS (inglés) significa lo mismo que tijera


def decidir_ganador(user_action, computer_action):   # función que compara las dos jugadas
    if user_action == computer_action:                # si son iguales...
        print("Empate")                               # ...empate
    elif user_action == ROCK:                         # si el usuario sacó piedra...
        if computer_action == SCISSORS:               # ...y el ordenador tijera
            print("Ganaste")                          # gana el usuario
        else:                                         # si no (el ordenador sacó papel)
            print("Perdiste")                         # pierde el usuario
    elif user_action == PAPER:                        # si el usuario sacó papel...
        if computer_action == ROCK:                   # ...y el ordenador piedra
            print("Ganaste")                          # gana el usuario
        else:                                         # si no (el ordenador sacó tijera)
            print("Perdiste")                         # pierde el usuario
    elif user_action == SCISSORS:                     # si el usuario sacó tijera...
        if computer_action == PAPER:                  # ...y el ordenador papel
            print("Ganaste")                          # gana el usuario
        else:                                         # si no (el ordenador sacó piedra)
            print("Perdiste")                         # pierde el usuario


def main():                                           # función principal del juego
    print("Piedra, papel o tijera (escribe 'salir' para terminar)")  # título e instrucciones
    while True:                                       # bucle infinito: una ronda tras otra
        user_action = input("\nElige piedra, papel o tijera: ").lower()  # lee la jugada y la pasa a minúsculas

        if user_action == "salir":                    # si escribe "salir"...
            break                                     # ...salimos del bucle (termina el juego)

        if user_action not in [ROCK, PAPER, SCISSORS]:  # si no es una jugada válida...
            print("Opción no válida")                 # ...avisamos
            continue                                  # y volvemos a preguntar

        computer_action = random.choice([ROCK, PAPER, SCISSORS])  # el ordenador elige al azar
        print("El ordenador eligió:", computer_action)  # mostramos su jugada
        decidir_ganador(user_action, computer_action)   # decidimos quién gana


if __name__ == "__main__":                            # solo se cumple si ejecutas este archivo directamente
    main()                                            # arranca el juego
