# ======================================================================
# P1/piedra_papel_tijera_v3_simple.py  ->  Piedra, papel o tijera (VERSIÓN 3: la más simple)
# Una sola ronda, sin bucle, sin marcador y sin validar lo que escribe el usuario.
# ======================================================================

# Tarea PIA01 - Piedra, Papel o Tijera
import random                                         # librería para elegir al azar

print("Piedra, papel o tijera")                       # título
jugador = input("Escribe piedra, papel o tijera: ")   # guarda lo que escribe el usuario en la variable "jugador"

ordenador = random.choice(["piedra", "papel", "tijera"])  # el ordenador elige una de las tres al azar
print("El ordenador eligió:", ordenador)              # mostramos la jugada del ordenador

if jugador == ordenador:                              # si son iguales...
    print("Empate")                                   # ...empate
elif jugador == "piedra" and ordenador == "tijera":   # piedra gana a tijera
    print("Ganaste")                                  # gana el jugador
elif jugador == "papel" and ordenador == "piedra":    # papel gana a piedra
    print("Ganaste")                                  # gana el jugador
elif jugador == "tijera" and ordenador == "papel":    # tijera gana a papel
    print("Ganaste")                                  # gana el jugador
else:                                                 # cualquier otro caso (incluido escribir algo raro)...
    print("Perdiste")                                 # ...cuenta como derrota
