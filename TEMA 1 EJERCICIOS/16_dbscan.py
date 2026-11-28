# ==============================================================================
#  EJEMPLO 16 · DBSCAN
#  Familia: APRENDIZAJE NO SUPERVISADO -> AGRUPAR
# ------------------------------------------------------------------------------
#  ¿QUÉ HACE?
#    Agrupa datos, como K-Means (ejemplo 3), pero:
#      ✔ NO hay que decirle cuántos grupos hay.
#      ✔ Encuentra grupos de CUALQUIER FORMA (lunas, anillos, churros...).
#      ✔ Marca como RUIDO los puntos sueltos que no son de ningún grupo.
#
#  ¿CÓMO APRENDE?
#    Mira alrededor de cada punto (un círculo de radio "eps"):
#      - Si dentro hay muchos vecinos (min_samples) -> es el CENTRO de un grupo.
#      - Los grupos crecen "contagiándose" de vecino en vecino.
#      - Si un punto está solo -> RUIDO (etiqueta -1).
#
#  IDEA PARA TONTITOS:
#    Mira una ciudad de noche desde un avión: las zonas con muchas luces
#    juntas son pueblos (grupos). Una luz sola en el campo es una casa
#    aislada (ruido).
#
#  ★ PRUEBA: lo comparamos con K-Means en datos con forma de LUNA.
# ==============================================================================


# ==============================================================================
#  PASO 1 · IMPORTAR LIBRERÍAS
# ==============================================================================
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons             # genera datos con forma de luna
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans                  # para comparar

# ★ ESPECÍFICO DE ESTE MODELO
from sklearn.cluster import DBSCAN


# ==============================================================================
#  PASO 2 · CONSEGUIR LOS DATOS
#  Dos "lunas" entrelazadas + 15 puntos sueltos de ruido.
#  (El modelo NO sabe nada de esto: solo recibe puntos.)
# ==============================================================================
X_lunas, _ = make_moons(n_samples=300, noise=0.06, random_state=42)
np.random.seed(42)
ruido = np.random.uniform(low=[-1.5, -1], high=[2.5, 1.5], size=(15, 2))
X = np.vstack([X_lunas, ruido])
print(f"Tenemos {len(X)} puntos sin etiquetas")


# ==============================================================================
#  PASO 3 · ESCALAR                       ★ IMPORTANTE: eps es una distancia
# ==============================================================================
X = StandardScaler().fit_transform(X)


# ==============================================================================
#  PASO 4 · CREAR EL MODELO               ★ ESPECÍFICO DE ESTE MODELO
#  eps         = radio del círculo para buscar vecinos
#  min_samples = cuántos vecinos hacen falta para ser "centro" de grupo
#  ¡NO le decimos cuántos grupos hay!
# ==============================================================================
modelo = DBSCAN(eps=0.3, min_samples=5)


# ==============================================================================
#  PASO 5 + 6 · ENTRENAR Y OBTENER LOS GRUPOS
# ==============================================================================
grupos = modelo.fit_predict(X)

num_grupos = len(set(grupos)) - (1 if -1 in grupos else 0)
num_ruido = np.sum(grupos == -1)
print(f"\nDBSCAN ha encontrado {num_grupos} grupos (¡él solo!)")
print(f"y ha marcado {num_ruido} puntos como ruido")
for g in sorted(set(grupos)):
    nombre = "RUIDO" if g == -1 else f"Grupo {g}"
    print(f"   {nombre:8s}: {np.sum(grupos == g)} puntos")


# ==============================================================================
#  PASO 7 · EVALUAR: comparar con K-Means
#  K-Means busca grupos REDONDOS, así que con lunas se equivoca.
# ==============================================================================
grupos_kmeans = KMeans(n_clusters=2, n_init=10, random_state=42).fit_predict(X)

print("\nAsí cambia el resultado según el valor de eps:")
for e in [0.1, 0.2, 0.3, 0.5, 0.8]:
    g = DBSCAN(eps=e, min_samples=5).fit_predict(X)
    n = len(set(g)) - (1 if -1 in g else 0)
    print(f"   eps = {e}: {n:2d} grupos, {np.sum(g == -1):3d} puntos de ruido")


# ==============================================================================
#  PASO 8 · VISUALIZAR
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

ax1.scatter(X[:, 0], X[:, 1], c=grupos_kmeans, cmap="coolwarm", s=20)
ax1.set_title("K-Means: corta las lunas por la mitad ✗")

colores = np.where(grupos == -1, "black", np.where(grupos == 0, "royalblue", "orangered"))
ax2.scatter(X[:, 0], X[:, 1], c=colores, s=20)
ax2.scatter([], [], c="black", label="Ruido (-1)")
ax2.legend()
ax2.set_title(f"DBSCAN: {num_grupos} lunas + ruido en negro ✓")

for ax in (ax1, ax2):
    ax.grid(alpha=0.3)
plt.tight_layout()
plt.show()
