# ======================================================================
# P1/piedra_papel_tijera_v2_intermedio.py  ->  Piedra, papel o tijera (VERSIÓN 2: intermedia)
# Sin funciones, todo en un bucle while. La jugada se escribe con texto,
# lleva marcador de victorias/derrotas/empates y se sale escribiendo 'salir'.
# ======================================================================

# Tarea PIA01 - Juego de Piedra, Papel o Tijera
import random                                         # librería para elegir al azar la jugada del ordenador

opciones = ["piedra", "papel", "tijera"]              # lista con las tres jugadas posibles

victorias = 0                                         # contador de partidas ganadas
derrotas = 0                                          # contador de partidas perdidas
empates = 0                                           # contador de empates

print("=== PIEDRA, PAPEL O TIJERA ===")               # título del juego
print("Escribe 'salir' para terminar")                # explicamos cómo salir

while True:                                           # bucle infinito: una ronda tras otra hasta el "break"
    jugador = input("\nElige piedra, papel o tijera: ").lower().strip()  # lee la jugada, la pasa a minúsculas y quita espacios

    if jugador == "salir":                            # si el usuario escribe "salir"...
        break                                         # ...rompemos el bucle y vamos al resultado final

    if jugador not in opciones:                       # si lo escrito no es piedra, papel ni tijera...
        print("Esa opción no vale, prueba otra vez.") # ...avisamos
        continue                                      # y saltamos al principio del bucle (nueva pregunta)

    ordenador = random.choice(opciones)               # el ordenador elige una jugada al azar
    print("El ordenador ha elegido:", ordenador)      # mostramos lo que eligió

    if jugador == ordenador:                          # si son iguales...
        print("Empate")                               # ...es empate
        empates += 1                                  # sumamos 1 a empates
    elif (jugador == "piedra" and ordenador == "tijera") or \
         (jugador == "papel" and ordenador == "piedra") or \
         (jugador == "tijera" and ordenador == "papel"):
        # (las tres líneas de arriba son UNA sola condición: la "\" al final permite partirla en varias líneas;
        #  se cumple si se da cualquiera de las tres combinaciones en las que gana el jugador)
        print("¡Has ganado!")                         # gana el jugador
        victorias += 1                                # sumamos 1 a victorias
    else:                                             # en cualquier otro caso...
        print("Has perdido")                          # ...pierde el jugador
        derrotas += 1                                 # sumamos 1 a derrotas

print("\n--- Resultado final ---")                    # al salir del bucle mostramos el marcador
print("Victorias:", victorias)                        # partidas ganadas
print("Derrotas:", derrotas)                          # partidas perdidas
print("Empates:", empates)                            # empates
