# ==============================================================================
#  EJEMPLO 6 · APRENDIZAJE POR REFUERZO CON Q-LEARNING
#  Familia: APRENDIZAJE POR REFUERZO
# ------------------------------------------------------------------------------
#  ¿QUÉ HACE?
#    Un "agente" (un robot) aprende a hacer algo PROBANDO y EQUIVOCÁNDOSE.
#    Nadie le da datos: él actúa y recibe PREMIOS o CASTIGOS.
#
#    Aquí: un robot está en un pasillo de 6 casillas y tiene que llegar
#    a la batería (casilla 5). Hay un agujero en la casilla 0.
#
#        [ 0 ]  [ 1 ]  [ 2 ]  [ 3 ]  [ 4 ]  [ 5 ]
#       AGUJERO          ROBOT              BATERÍA
#        -10                                 +10
#
#  ¿CÓMO APRENDE?
#    Rellena una TABLA (la "tabla Q") que dice, para cada casilla, cuánto
#    de buena es cada acción (ir a la IZQUIERDA o a la DERECHA).
#    Al principio la tabla está a 0 y se mueve al azar. Cada vez que gana
#    o pierde, actualiza la tabla. Tras muchas partidas, ya sabe qué hacer.
#
#  IDEA PARA TONTITOS:
#    Como enseñar a un perro: galleta si lo hace bien, "¡NO!" si lo hace mal.
#
#  ★ GRAN DIFERENCIA CON TODOS LOS DEMÁS:
#    - NO usa scikit-learn. NO hay X ni y. NO hay .fit() ni .predict().
#    - Lo programamos nosotros con un bucle de PARTIDAS (episodios).
#    - Solo necesita numpy.
# ==============================================================================


# ==============================================================================
#  PASO 1 · IMPORTAR LIBRERÍAS
# ==============================================================================
import numpy as np
import matplotlib.pyplot as plt


# ==============================================================================
#  PASO 2 · DEFINIR EL MUNDO (el "entorno")   ★ ESPECÍFICO DE REFUERZO
#  En vez de datos, definimos las REGLAS del juego.
# ==============================================================================
NUM_CASILLAS = 6
INICIO = 2
AGUJERO = 0
BATERIA = 5
ACCIONES = ["IZQUIERDA", "DERECHA"]           # acción 0 y acción 1


def mover(casilla, accion):
    """Mueve al robot y devuelve: (nueva casilla, premio, ¿se acabó?)"""
    if accion == 0:
        casilla -= 1
    else:
        casilla += 1

    if casilla == BATERIA:
        return casilla, +10, True          # ¡premio gordo!
    if casilla == AGUJERO:
        return casilla, -10, True          # ¡castigo!
    return casilla, -1, False              # cada paso cuesta 1 (para que no pierda el tiempo)


# ==============================================================================
#  PASO 3 · PREPARAR LA TABLA Q
#  Filas = casillas (6), columnas = acciones (2). Empieza todo a 0.
# ==============================================================================
tabla_Q = np.zeros((NUM_CASILLAS, len(ACCIONES)))


# ==============================================================================
#  PASO 4 · AJUSTES DEL APRENDIZAJE     ★ ESPECÍFICO DE Q-LEARNING
#  alpha   (velocidad de aprendizaje): cuánto cambia la tabla en cada paso.
#  gamma   (paciencia): cuánto valora premios FUTUROS (0 = solo el ahora).
#  epsilon (curiosidad): % de veces que prueba algo al azar para explorar.
# ==============================================================================
alpha = 0.5
gamma = 0.9
epsilon = 0.3
PARTIDAS = 200

np.random.seed(42)


# ==============================================================================
#  PASO 5 · ENTRENAR = JUGAR MUCHAS PARTIDAS
# ==============================================================================
premios_por_partida = []

for partida in range(PARTIDAS):
    casilla = INICIO
    premio_total = 0
    terminado = False

    while not terminado:
        # 5a) ELEGIR ACCIÓN: a veces explora (azar), a veces usa lo aprendido
        if np.random.rand() < epsilon:
            accion = np.random.randint(2)                 # explorar
        else:
            accion = np.argmax(tabla_Q[casilla])          # usar lo mejor conocido

        # 5b) HACER LA ACCIÓN y ver qué pasa
        nueva_casilla, premio, terminado = mover(casilla, accion)

        # 5c) ACTUALIZAR LA TABLA (la fórmula mágica de Q-Learning)
        #     valor_nuevo = valor_viejo + alpha * (lo que obtuve - lo que esperaba)
        mejor_futuro = 0 if terminado else np.max(tabla_Q[nueva_casilla])
        objetivo = premio + gamma * mejor_futuro
        tabla_Q[casilla, accion] += alpha * (objetivo - tabla_Q[casilla, accion])

        casilla = nueva_casilla
        premio_total += premio

    premios_por_partida.append(premio_total)

print(f"Ha jugado {PARTIDAS} partidas.\n")


# ==============================================================================
#  PASO 6 · VER LO QUE HA APRENDIDO (la tabla Q)
#  El número más alto de cada fila es la mejor acción en esa casilla.
# ==============================================================================
print("TABLA Q aprendida:")
print("   Casilla   IZQUIERDA   DERECHA   ->  Mejor acción")
for c in range(NUM_CASILLAS):
    if c in (AGUJERO, BATERIA):
        nombre = "AGUJERO" if c == AGUJERO else "BATERÍA"
        print(f"     {c}         ---        ---     ->  ({nombre}, fin)")
    else:
        mejor = ACCIONES[np.argmax(tabla_Q[c])]
        print(f"     {c}       {tabla_Q[c, 0]:6.2f}     {tabla_Q[c, 1]:6.2f}   ->  {mejor}")


# ==============================================================================
#  PASO 7 · EVALUAR: que juegue UNA partida sin explorar (solo lo aprendido)
# ==============================================================================
casilla = INICIO
camino = [casilla]
terminado = False
while not terminado:
    accion = np.argmax(tabla_Q[casilla])
    casilla, premio, terminado = mover(casilla, accion)
    camino.append(casilla)

print(f"\nCamino del robot entrenado: {' -> '.join(map(str, camino))}")
print("¡Llega a la batería!" if camino[-1] == BATERIA else "Se ha caído al agujero...")


# ==============================================================================
#  PASO 8 · VISUALIZAR: ¿mejora con las partidas?
# ==============================================================================
media_movil = np.convolve(premios_por_partida, np.ones(10) / 10, mode="valid")

plt.figure(figsize=(10, 5))
plt.plot(premios_por_partida, color="lightgray", label="Premio de cada partida")
plt.plot(range(9, PARTIDAS), media_movil, color="green", linewidth=3,
         label="Media de las últimas 10")
plt.axhline(8, color="red", linestyle="--", label="Máximo posible (+8)")
plt.title("El robot aprende: el premio sube con las partidas")
plt.xlabel("Partida")
plt.ylabel("Premio total")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
