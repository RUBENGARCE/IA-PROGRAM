# ==============================================================================
#  EJEMPLO 3 · CLUSTERING CON K-MEANS
#  Familia: APRENDIZAJE NO SUPERVISADO -> AGRUPAR (clustering)
# ------------------------------------------------------------------------------
#  ¿QUÉ HACE?
#    Agrupa datos PARECIDOS entre sí. Nadie le dice cuáles son los grupos.
#    Aquí: tenemos 300 casas con su consumo de luz de DÍA y de NOCHE, y
#    queremos descubrir qué TIPOS de casas hay.
#
#  ¿CÓMO APRENDE?  (K = número de grupos que le pedimos)
#    1. Pone K "centros" al azar.
#    2. Cada casa se une al centro más cercano.
#    3. Cada centro se mueve al medio de sus casas.
#    4. Repite 2 y 3 hasta que los centros ya no se mueven.
#
#  ★ GRAN DIFERENCIA CON LOS EJEMPLOS 1 y 2:
#    - NO hay "y" (no hay respuestas correctas). Solo X.
#    - NO hay train/test, porque no hay nada que "acertar".
#    - .fit(X) en vez de .fit(X, y)
# ==============================================================================


# ==============================================================================
#  PASO 1 · IMPORTAR LIBRERÍAS
# ==============================================================================
import os                                            # para crear y abrir el .txt con la explicación del gráfico
import numpy as np                                   # cálculos con números
import matplotlib.pyplot as plt                      # gráficos

# ★ ESPECÍFICO DE ESTE MODELO
from sklearn.cluster import KMeans                   # el algoritmo de agrupación K-Means


# ==============================================================================
#  PASO 2 · CONSEGUIR LOS DATOS
#  Inventamos 3 tipos de casas (pero el modelo NO lo sabe):
#    - Gente que trabaja fuera:  poco de día, mucho de noche
#    - Teletrabajo:              mucho de día, medio de noche
#    - Casa vacía / ahorradores: poco de día, poco de noche
# ==============================================================================
np.random.seed(42)                                   # semilla: siempre los mismos datos

trabajan_fuera = np.random.normal([2, 8], 0.8, size=(100, 2))  # 100 casas alrededor de (día 2, noche 8) con dispersión 0.8
teletrabajo = np.random.normal([7, 6], 0.8, size=(100, 2))     # 100 casas alrededor de (día 7, noche 6)
ahorradores = np.random.normal([2, 2], 0.8, size=(100, 2))     # 100 casas alrededor de (día 2, noche 2)

# Lo juntamos todo y lo mezclamos: el modelo recibe un montón sin etiquetas
X = np.vstack([trabajan_fuera, teletrabajo, ahorradores])  # apila las tres tablas una debajo de otra: 300 filas x 2 columnas
np.random.shuffle(X)                                 # baraja las filas para que no estén ordenadas por grupo

print("Primeras 5 casas (kWh día, kWh noche):")      # título
for dia, noche in X[:5]:                             # recorre las 5 primeras filas, separando sus dos columnas
    print(f"   día {dia:4.1f}   noche {noche:4.1f}") # muestra el consumo con 1 decimal

# ★ NO HAY "y"  ->  NO HAY PASO DE SEPARAR TRAIN / TEST


# ==============================================================================
#  PASO 3 · ¿CUÁNTOS GRUPOS?  -> "MÉTODO DEL CODO"   ★ ESPECÍFICO DE K-MEANS
#  Probamos K = 1..8 y miramos la "inercia" (lo dispersos que están los grupos).
#  Donde la curva deja de bajar mucho (el "codo") está el K bueno.
# ==============================================================================
inercias = []                                        # lista vacía donde guardaremos la inercia de cada K
for k in range(1, 9):                                # probamos K = 1, 2, ..., 8
    prueba = KMeans(n_clusters=k, n_init=10, random_state=42)  # modelo con k grupos
    prueba.fit(X)                                    # lo entrenamos
    inercias.append(prueba.inertia_)                 # guardamos su inercia (suma de distancias² de cada casa a su centro)
print("\nInercia para K = 1..8:", [round(i) for i in inercias])  # mostramos las inercias redondeadas
print("   -> Baja mucho hasta K=3 y luego casi nada: ¡hay 3 grupos!")  # conclusión


# ==============================================================================
#  PASO 4 · CREAR EL MODELO               ★ ESPECÍFICO DE ESTE MODELO
#  n_clusters = cuántos grupos queremos (lo hemos sacado del codo)
#  n_init     = cuántas veces lo intenta con centros distintos (se queda el mejor)
# ==============================================================================
modelo = KMeans(n_clusters=3, n_init=10, random_state=42)  # K-Means con 3 grupos


# ==============================================================================
#  PASO 5 · ENTRENAR                       ★ .fit(X)  SIN y
# ==============================================================================
modelo.fit(X)                                        # busca los 3 grupos (solo con X: no hay respuestas)

grupos = modelo.labels_                              # grupo (0, 1 o 2) asignado a cada casa
centros = modelo.cluster_centers_                    # el "punto medio" de cada grupo

print("\nCentros de cada grupo encontrado:")         # título
for i, (dia, noche) in enumerate(centros):           # enumerate da el número de grupo (i) y su centro
    cuantas = np.sum(grupos == i)                    # cuenta cuántas casas tienen el grupo i (True cuenta como 1)
    print(f"   Grupo {i}: día {dia:.1f} kWh, noche {noche:.1f} kWh  ({cuantas} casas)")  # mostramos el centro y el tamaño


# ==============================================================================
#  PASO 6 · PREDECIR: ¿a qué grupo pertenece una casa nueva?
# ==============================================================================
casa_nueva = [[6.5, 5.5]]                            # casa con 6.5 kWh de día y 5.5 de noche
grupo_nuevo = modelo.predict(casa_nueva)[0]          # le asigna el grupo cuyo centro esté más cerca
print(f"\nUna casa con día 6.5 y noche 5.5 pertenece al grupo {grupo_nuevo}")  # mostramos el grupo
print("   (Los números de grupo no significan nada: TÚ decides qué nombre ponerles)")  # aclaración


# ==============================================================================
#  PASO 7 · EVALUAR                        ★ ESPECÍFICO DE NO SUPERVISADO
#  No hay "% de aciertos" porque no hay respuestas correctas.
#  Se evalúa mirando: ¿los grupos tienen sentido? (lo vemos en el gráfico)
# ==============================================================================


# ==============================================================================
#  PASO 8 · VISUALIZAR
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))  # dos gráficos lado a lado

ax1.plot(range(1, 9), inercias, "o-", color="purple")  # línea con puntos: inercia para cada K ("o-" = círculos unidos)
ax1.axvline(3, color="red", linestyle="--", label="El codo: K = 3")  # línea vertical discontinua en K = 3
ax1.set_title("Método del codo")                     # título
ax1.set_xlabel("Número de grupos (K)")               # eje horizontal
ax1.set_ylabel("Inercia (más bajo = grupos más apretados)")  # eje vertical
ax1.legend()                                         # leyenda
ax1.grid(alpha=0.3)                                  # cuadrícula

ax2.scatter(X[:, 0], X[:, 1], c=grupos, cmap="viridis", alpha=0.7)  # X[:, 0] = columna día, X[:, 1] = columna noche; color según grupo
ax2.scatter(centros[:, 0], centros[:, 1], c="red", marker="X", s=300, label="Centros")  # centros como X rojas grandes (s = tamaño)
ax2.set_title("Grupos que ha encontrado K-Means")    # título
ax2.set_xlabel("Consumo de DÍA (kWh)")               # eje horizontal
ax2.set_ylabel("Consumo de NOCHE (kWh)")             # eje vertical
ax2.legend()                                         # leyenda
ax2.grid(alpha=0.3)                                  # cuadrícula

plt.tight_layout()                                   # ajusta márgenes


# ==============================================================================
#  EXPLICACIÓN DEL GRÁFICO EN UN .TXT  (se crea y se abre al ejecutar)
# ==============================================================================
explicacion = f"""EXPLICACIÓN DEL GRÁFICO · 03 CLUSTERING CON K-MEANS
===================================================

La ventana tiene DOS gráficos.

GRÁFICO IZQUIERDO: MÉTODO DEL CODO
- Eje horizontal: cuántos grupos (K) le pedimos a K-Means (de 1 a 8).
- Eje vertical: la "inercia" = lo separadas que quedan las casas del centro de su grupo.
  Cuanto más baja, más "apretados" están los grupos.
- La curva siempre baja (más grupos = cada casa tiene un centro más cerca), pero
  llega un punto en el que bajar ya casi no compensa: ese doblez es el "CODO".
- La línea roja discontinua marca el codo en K = 3: hay 3 tipos de casas.

GRÁFICO DERECHO: LOS GRUPOS ENCONTRADOS
- Eje horizontal: consumo de luz de DÍA (kWh).
- Eje vertical: consumo de luz de NOCHE (kWh).
- Cada punto es una casa, pintada con el color del grupo que le ha asignado K-Means.
- Las X ROJAS grandes son los CENTROS de cada grupo (la "casa media" del grupo).
- Interpretación de las tres nubes:
    arriba a la izquierda (poco día, mucha noche)  -> gente que trabaja fuera
    a la derecha (mucho día)                       -> teletrabajo
    abajo a la izquierda (poco día y poca noche)   -> casas vacías / ahorradores
- Importante: al modelo NUNCA le dijimos estos tipos. Los ha descubierto solo.
  El número de grupo (0, 1, 2) no significa nada: el nombre se lo pones tú.

RESULTADOS DE ESTA EJECUCIÓN
""" + "".join(f"- Grupo {i}: centro en día {c[0]:.1f} kWh, noche {c[1]:.1f} kWh ({np.sum(grupos == i)} casas)\n"
              for i, c in enumerate(centros))        # añade una línea por grupo con su centro y tamaño
ruta_txt = os.path.splitext(os.path.abspath(__file__))[0] + "_explicacion.txt"  # misma carpeta y nombre que este .py + _explicacion.txt
with open(ruta_txt, "w", encoding="utf-8") as archivo:  # crea el .txt
    archivo.write(explicacion)                       # escribe la explicación
print(f"\nExplicación del gráfico guardada en: {ruta_txt}")  # avisamos de dónde está
os.startfile(ruta_txt)                               # abre el .txt en el Bloc de notas (Windows)

plt.show()                                           # muestra el gráfico
