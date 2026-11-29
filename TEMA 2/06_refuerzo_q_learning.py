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
import os                                     # para crear y abrir el .txt con la explicación del gráfico
import numpy as np                            # cálculos con números y tablas
import matplotlib.pyplot as plt               # gráficos


# ==============================================================================
#  PASO 2 · DEFINIR EL MUNDO (el "entorno")   ★ ESPECÍFICO DE REFUERZO
#  En vez de datos, definimos las REGLAS del juego.
# ==============================================================================
NUM_CASILLAS = 6                              # el pasillo tiene casillas 0 a 5
INICIO = 2                                    # el robot empieza en la casilla 2
AGUJERO = 0                                   # en la casilla 0 está el agujero
BATERIA = 5                                   # en la casilla 5 está la batería
ACCIONES = ["IZQUIERDA", "DERECHA"]           # acción 0 y acción 1


def mover(casilla, accion):                   # aplica una acción y dice qué ocurre
    """Mueve al robot y devuelve: (nueva casilla, premio, ¿se acabó?)"""
    if accion == 0:                           # acción 0 = izquierda...
        casilla -= 1                          # ...resta 1 a la casilla
    else:                                     # acción 1 = derecha...
        casilla += 1                          # ...suma 1 a la casilla

    if casilla == BATERIA:                    # si llega a la batería...
        return casilla, +10, True             # ¡premio gordo! (+10 y fin de partida)
    if casilla == AGUJERO:                    # si cae al agujero...
        return casilla, -10, True             # ¡castigo! (-10 y fin de partida)
    return casilla, -1, False                 # cada paso cuesta 1 (para que no pierda el tiempo); la partida sigue


# ==============================================================================
#  PASO 3 · PREPARAR LA TABLA Q
#  Filas = casillas (6), columnas = acciones (2). Empieza todo a 0.
# ==============================================================================
tabla_Q = np.zeros((NUM_CASILLAS, len(ACCIONES)))  # tabla 6 x 2 llena de ceros


# ==============================================================================
#  PASO 4 · AJUSTES DEL APRENDIZAJE     ★ ESPECÍFICO DE Q-LEARNING
#  alpha   (velocidad de aprendizaje): cuánto cambia la tabla en cada paso.
#  gamma   (paciencia): cuánto valora premios FUTUROS (0 = solo el ahora).
#  epsilon (curiosidad): % de veces que prueba algo al azar para explorar.
# ==============================================================================
alpha = 0.5                                   # aprende a velocidad media
gamma = 0.9                                   # valora mucho el futuro
epsilon = 0.3                                 # 30 % de las veces explora al azar
PARTIDAS = 200                                # número de partidas de entrenamiento

np.random.seed(42)                            # semilla: siempre el mismo azar


# ==============================================================================
#  PASO 5 · ENTRENAR = JUGAR MUCHAS PARTIDAS
# ==============================================================================
premios_por_partida = []                      # aquí guardaremos el premio total de cada partida

for partida in range(PARTIDAS):               # repetimos 200 partidas
    casilla = INICIO                          # cada partida empieza en la casilla 2
    premio_total = 0                          # premio acumulado de esta partida
    terminado = False                         # la partida aún no ha acabado

    while not terminado:                      # mientras no llegue a la batería o al agujero
        # 5a) ELEGIR ACCIÓN: a veces explora (azar), a veces usa lo aprendido
        if np.random.rand() < epsilon:        # número al azar entre 0 y 1; si es < 0.3 (30 % de las veces)...
            accion = np.random.randint(2)     # explorar: acción al azar (0 o 1)
        else:                                 # el otro 70 %...
            accion = np.argmax(tabla_Q[casilla])  # usar lo mejor conocido: argmax = posición del valor más alto de la fila

        # 5b) HACER LA ACCIÓN y ver qué pasa
        nueva_casilla, premio, terminado = mover(casilla, accion)  # movemos y recogemos los 3 resultados

        # 5c) ACTUALIZAR LA TABLA (la fórmula mágica de Q-Learning)
        #     valor_nuevo = valor_viejo + alpha * (lo que obtuve - lo que esperaba)
        mejor_futuro = 0 if terminado else np.max(tabla_Q[nueva_casilla])  # lo mejor que se puede conseguir desde la nueva casilla (0 si se acabó)
        objetivo = premio + gamma * mejor_futuro  # premio de ahora + futuro "descontado" por la paciencia
        tabla_Q[casilla, accion] += alpha * (objetivo - tabla_Q[casilla, accion])  # acercamos el valor viejo al objetivo

        casilla = nueva_casilla               # el robot pasa a la nueva casilla
        premio_total += premio                # sumamos el premio de este paso

    premios_por_partida.append(premio_total)  # al acabar la partida, guardamos su premio total

print(f"Ha jugado {PARTIDAS} partidas.\n")    # resumen


# ==============================================================================
#  PASO 6 · VER LO QUE HA APRENDIDO (la tabla Q)
#  El número más alto de cada fila es la mejor acción en esa casilla.
# ==============================================================================
print("TABLA Q aprendida:")                   # título
print("   Casilla   IZQUIERDA   DERECHA   ->  Mejor acción")  # cabecera
for c in range(NUM_CASILLAS):                 # recorremos cada casilla
    if c in (AGUJERO, BATERIA):               # si es una casilla final...
        nombre = "AGUJERO" if c == AGUJERO else "BATERÍA"  # ...ponemos su nombre
        print(f"     {c}         ---        ---     ->  ({nombre}, fin)")  # y no tiene acciones
    else:                                     # casillas normales
        mejor = ACCIONES[np.argmax(tabla_Q[c])]  # nombre de la acción con más valor
        print(f"     {c}       {tabla_Q[c, 0]:6.2f}     {tabla_Q[c, 1]:6.2f}   ->  {mejor}")  # valores de izquierda y derecha


# ==============================================================================
#  PASO 7 · EVALUAR: que juegue UNA partida sin explorar (solo lo aprendido)
# ==============================================================================
casilla = INICIO                              # empieza en la casilla 2
camino = [casilla]                            # lista con las casillas que va visitando
terminado = False                             # la partida no ha acabado
while not terminado:                          # hasta que llegue a un final
    accion = np.argmax(tabla_Q[casilla])      # siempre la mejor acción (sin azar)
    casilla, premio, terminado = mover(casilla, accion)  # se mueve
    camino.append(casilla)                    # apuntamos la casilla

print(f"\nCamino del robot entrenado: {' -> '.join(map(str, camino))}")  # map(str, ...) pasa los números a texto y join los une con flechas
print("¡Llega a la batería!" if camino[-1] == BATERIA else "Se ha caído al agujero...")  # camino[-1] = última casilla


# ==============================================================================
#  PASO 8 · VISUALIZAR: ¿mejora con las partidas?
# ==============================================================================
media_movil = np.convolve(premios_por_partida, np.ones(10) / 10, mode="valid")  # media de cada 10 partidas seguidas (suaviza la curva)

plt.figure(figsize=(10, 5))                   # ventana de 10 x 5
plt.plot(premios_por_partida, color="lightgray", label="Premio de cada partida")  # línea gris: premio de cada partida
plt.plot(range(9, PARTIDAS), media_movil, color="green", linewidth=3,  # línea verde gruesa: la media móvil (empieza en la partida 9)
         label="Media de las últimas 10")     # su etiqueta
plt.axhline(8, color="red", linestyle="--", label="Máximo posible (+8)")  # línea horizontal en 8 (3 pasos: -1 -1 +10)
plt.title("El robot aprende: el premio sube con las partidas")  # título
plt.xlabel("Partida")                         # eje horizontal
plt.ylabel("Premio total")                    # eje vertical
plt.legend()                                  # leyenda
plt.grid(alpha=0.3)                           # cuadrícula
plt.tight_layout()                            # ajusta márgenes


# ==============================================================================
#  EXPLICACIÓN DEL GRÁFICO EN UN .TXT  (se crea y se abre al ejecutar)
# ==============================================================================
explicacion = f"""EXPLICACIÓN DEL GRÁFICO · 06 APRENDIZAJE POR REFUERZO (Q-LEARNING)
=================================================================

¿QUÉ SE VE?
- Eje horizontal: el número de partida (de 0 a {PARTIDAS - 1}).
- Eje vertical: el premio total que consiguió el robot en esa partida.
- Línea GRIS: el premio de cada partida, una a una. Sube y baja mucho porque el robot
  a veces explora al azar ({epsilon * 100:.0f} % de las veces) y se equivoca a propósito.
- Línea VERDE gruesa: la media de las últimas 10 partidas. Sirve para ver la tendencia
  sin tanto "ruido".
- Línea ROJA discontinua: el máximo posible, +8. Es lo que consigue el robot si va
  directo a la batería: 3 pasos (-1, -1) y la batería (+10) -> -1 -1 +10 = +8.

¿CÓMO SE INTERPRETA?
- Al principio la línea verde está baja: el robot no sabe nada, va al azar y a veces cae
  al agujero (-10).
- Con las partidas la línea verde SUBE y se acerca a la roja: el robot ha aprendido el
  camino bueno (ir siempre a la DERECHA).
- No llega a pegarse del todo a la roja porque sigue explorando al azar de vez en cuando.

RESULTADOS DE ESTA EJECUCIÓN
- Camino del robot ya entrenado (sin explorar): {' -> '.join(map(str, camino))}
- Media del premio en las 10 últimas partidas: {np.mean(premios_por_partida[-10:]):.1f}
"""                                           # texto con la explicación
ruta_txt = os.path.splitext(os.path.abspath(__file__))[0] + "_explicacion.txt"  # misma carpeta y nombre que este .py + _explicacion.txt
with open(ruta_txt, "w", encoding="utf-8") as archivo:  # crea el .txt
    archivo.write(explicacion)                # escribe la explicación
print(f"\nExplicación del gráfico guardada en: {ruta_txt}")  # avisamos de dónde está
os.startfile(ruta_txt)                        # abre el .txt en el Bloc de notas (Windows)

plt.show()                                    # muestra el gráfico
