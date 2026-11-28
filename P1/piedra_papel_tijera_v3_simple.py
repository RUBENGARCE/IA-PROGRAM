# ======================================================================
# P1/piedra_papel_tijera_v3_simple.py  ->  Piedra, papel o tijera (VERSIÓN 3: la más simple)
# Una sola ronda, sin bucle, sin marcador y sin validar lo que escribe el usuario.
# ======================================================================

# Tarea PIA01 - Piedra, Papel o Tijera
import random

print("Piedra, papel o tijera")
jugador = input("Escribe piedra, papel o tijera: ")

ordenador = random.choice(["piedra", "papel", "tijera"])
print("El ordenador eligió:", ordenador)

if jugador == ordenador:
    print("Empate")
elif jugador == "piedra" and ordenador == "tijera":
    print("Ganaste")
elif jugador == "papel" and ordenador == "piedra":
    print("Ganaste")
elif jugador == "tijera" and ordenador == "papel":
    print("Ganaste")
else:
    print("Perdiste")