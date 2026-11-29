# Tarea PIA01 - Piedra, Papel o Tijera
import random                                         # librería para elegir al azar la jugada del ordenador

# Constantes
PIEDRA = "piedra"                                     # en MAYÚSCULAS por convenio: es un valor que no cambia
PAPEL = "papel"                                       # constante para papel
TIJERA = "tijera"                                     # constante para tijera


def decidir_ganador(user_action, computer_action):   # función que compara las dos jugadas
    if user_action == computer_action:                # si son iguales...
        print("Empate")                               # ...empate
    elif user_action == PIEDRA:                       # si el usuario sacó piedra...
        if computer_action == TIJERA:                 # ...y el ordenador tijera
            print("Ganaste")                          # gana el usuario
        else:                                         # si no (el ordenador sacó papel)
            print("Perdiste")                         # pierde el usuario
    elif user_action == PAPEL:                        # si el usuario sacó papel...
        if computer_action == PIEDRA:                 # ...y el ordenador piedra
            print("Ganaste")                          # gana el usuario
        else:                                         # si no (el ordenador sacó tijera)
            print("Perdiste")                         # pierde el usuario
    elif user_action == TIJERA:                       # si el usuario sacó tijera...
        if computer_action == PAPEL:                  # ...y el ordenador papel
            print("Ganaste")                          # gana el usuario
        else:                                         # si no (el ordenador sacó piedra)
            print("Perdiste")                         # pierde el usuario


def main():                                           # función principal del juego
    print("Piedra, papel o tijera")                   # título
    while True:                                       # bucle infinito: una ronda tras otra
        user_action = input("\nElige piedra, papel o tijera: ").lower()  # lee la jugada en minúsculas

        if user_action not in [PIEDRA, PAPEL, TIJERA]:  # si no es una jugada válida...
            print("Opción no válida")                 # ...avisamos
            continue                                  # y volvemos a preguntar

        computer_action = random.choice([PIEDRA, PAPEL, TIJERA])  # el ordenador elige al azar
        print("El ordenador eligió:", computer_action)  # mostramos su jugada
        decidir_ganador(user_action, computer_action)   # decidimos quién gana

        seguir = input("\nPulsa X para salir o Enter para continuar: ").lower()  # preguntamos si quiere seguir
        if seguir == "x":                             # si pulsa X...
            break                                     # ...salimos del bucle


if __name__ == "__main__":                            # solo se cumple si ejecutas este archivo directamente
    main()                                            # arranca el juego
