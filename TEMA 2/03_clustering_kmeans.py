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
import numpy as np
import matplotlib.pyplot as plt

# ★ ESPECÍFICO DE ESTE MODELO
from sklearn.cluster import KMeans


# ==============================================================================
#  PASO 2 · CONSEGUIR LOS DATOS
#  Inventamos 3 tipos de casas (pero el modelo NO lo sabe):
#    - Gente que trabaja fuera:  poco de día, mucho de noche
#    - Teletrabajo:              mucho de día, medio de noche
#    - Casa vacía / ahorradores: poco de día, poco de noche
# ==============================================================================
np.random.seed(42)

trabajan_fuera = np.random.normal([2, 8], 0.8, size=(100, 2))
teletrabajo = np.random.normal([7, 6], 0.8, size=(100, 2))
ahorradores = np.random.normal([2, 2], 0.8, size=(100, 2))

# Lo juntamos todo y lo mezclamos: el modelo recibe un montón sin etiquetas
X = np.vstack([trabajan_fuera, teletrabajo, ahorradores])
np.random.shuffle(X)

print("Primeras 5 casas (kWh día, kWh noche):")
for dia, noche in X[:5]:
    print(f"   día {dia:4.1f}   noche {noche:4.1f}")

# ★ NO HAY "y"  ->  NO HAY PASO DE SEPARAR TRAIN / TEST


# ==============================================================================
#  PASO 3 · ¿CUÁNTOS GRUPOS?  -> "MÉTODO DEL CODO"   ★ ESPECÍFICO DE K-MEANS
#  Probamos K = 1..8 y miramos la "inercia" (lo dispersos que están los grupos).
#  Donde la curva deja de bajar mucho (el "codo") está el K bueno.
# ==============================================================================
inercias = []
for k in range(1, 9):
    prueba = KMeans(n_clusters=k, n_init=10, random_state=42)
    prueba.fit(X)
    inercias.append(prueba.inertia_)
print("\nInercia para K = 1..8:", [round(i) for i in inercias])
print("   -> Baja mucho hasta K=3 y luego casi nada: ¡hay 3 grupos!")


# ==============================================================================
#  PASO 4 · CREAR EL MODELO               ★ ESPECÍFICO DE ESTE MODELO
#  n_clusters = cuántos grupos queremos (lo hemos sacado del codo)
#  n_init     = cuántas veces lo intenta con centros distintos (se queda el mejor)
# ==============================================================================
modelo = KMeans(n_clusters=3, n_init=10, random_state=42)


# ==============================================================================
#  PASO 5 · ENTRENAR                       ★ .fit(X)  SIN y
# ==============================================================================
modelo.fit(X)

grupos = modelo.labels_                  # grupo (0, 1 o 2) de cada casa
centros = modelo.cluster_centers_        # el "punto medio" de cada grupo

print("\nCentros de cada grupo encontrado:")
for i, (dia, noche) in enumerate(centros):
    cuantas = np.sum(grupos == i)
    print(f"   Grupo {i}: día {dia:.1f} kWh, noche {noche:.1f} kWh  ({cuantas} casas)")


# ==============================================================================
#  PASO 6 · PREDECIR: ¿a qué grupo pertenece una casa nueva?
# ==============================================================================
casa_nueva = [[6.5, 5.5]]
grupo_nuevo = modelo.predict(casa_nueva)[0]
print(f"\nUna casa con día 6.5 y noche 5.5 pertenece al grupo {grupo_nuevo}")
print("   (Los números de grupo no significan nada: TÚ decides qué nombre ponerles)")


# ==============================================================================
#  PASO 7 · EVALUAR                        ★ ESPECÍFICO DE NO SUPERVISADO
#  No hay "% de aciertos" porque no hay respuestas correctas.
#  Se evalúa mirando: ¿los grupos tienen sentido? (lo vemos en el gráfico)
# ==============================================================================


# ==============================================================================
#  PASO 8 · VISUALIZAR
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

ax1.plot(range(1, 9), inercias, "o-", color="purple")
ax1.axvline(3, color="red", linestyle="--", label="El codo: K = 3")
ax1.set_title("Método del codo")
ax1.set_xlabel("Número de grupos (K)")
ax1.set_ylabel("Inercia (más bajo = grupos más apretados)")
ax1.legend()
ax1.grid(alpha=0.3)

ax2.scatter(X[:, 0], X[:, 1], c=grupos, cmap="viridis", alpha=0.7)
ax2.scatter(centros[:, 0], centros[:, 1], c="red", marker="X", s=300, label="Centros")
ax2.set_title("Grupos que ha encontrado K-Means")
ax2.set_xlabel("Consumo de DÍA (kWh)")
ax2.set_ylabel("Consumo de NOCHE (kWh)")
ax2.legend()
ax2.grid(alpha=0.3)

plt.tight_layout()
plt.show()
