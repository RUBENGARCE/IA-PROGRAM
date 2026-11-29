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
import os                                           # para crear y abrir el .txt con la explicación del gráfico
import numpy as np                                  # cálculos con números
import matplotlib.pyplot as plt                     # gráficos
from sklearn.datasets import make_moons             # genera datos con forma de luna
from sklearn.preprocessing import StandardScaler    # escalador
from sklearn.cluster import KMeans                  # para comparar

# ★ ESPECÍFICO DE ESTE MODELO
from sklearn.cluster import DBSCAN                  # agrupación por densidad


# ==============================================================================
#  PASO 2 · CONSEGUIR LOS DATOS
#  Dos "lunas" entrelazadas + 15 puntos sueltos de ruido.
#  (El modelo NO sabe nada de esto: solo recibe puntos.)
# ==============================================================================
X_lunas, _ = make_moons(n_samples=300, noise=0.06, random_state=42)  # 300 puntos en dos lunas; "_" descarta las etiquetas reales
np.random.seed(42)                                  # semilla
ruido = np.random.uniform(low=[-1.5, -1], high=[2.5, 1.5], size=(15, 2))  # 15 puntos al azar repartidos por toda la zona
X = np.vstack([X_lunas, ruido])                     # juntamos lunas y ruido: 315 filas x 2 columnas
print(f"Tenemos {len(X)} puntos sin etiquetas")     # cuántos puntos hay


# ==============================================================================
#  PASO 3 · ESCALAR                       ★ IMPORTANTE: eps es una distancia
# ==============================================================================
X = StandardScaler().fit_transform(X)               # creamos el escalador y lo aplicamos en una sola línea


# ==============================================================================
#  PASO 4 · CREAR EL MODELO               ★ ESPECÍFICO DE ESTE MODELO
#  eps         = radio del círculo para buscar vecinos
#  min_samples = cuántos vecinos hacen falta para ser "centro" de grupo
#  ¡NO le decimos cuántos grupos hay!
# ==============================================================================
modelo = DBSCAN(eps=0.3, min_samples=5)             # radio 0.3 y al menos 5 vecinos


# ==============================================================================
#  PASO 5 + 6 · ENTRENAR Y OBTENER LOS GRUPOS
# ==============================================================================
grupos = modelo.fit_predict(X)                      # entrena y devuelve el grupo de cada punto (-1 = ruido)

num_grupos = len(set(grupos)) - (1 if -1 in grupos else 0)  # set quita repetidos; restamos 1 si existe el "grupo" -1 (ruido)
num_ruido = np.sum(grupos == -1)                    # cuántos puntos son ruido
print(f"\nDBSCAN ha encontrado {num_grupos} grupos (¡él solo!)")  # resultado
print(f"y ha marcado {num_ruido} puntos como ruido")  # resultado
for g in sorted(set(grupos)):                       # recorremos cada grupo distinto, ordenado
    nombre = "RUIDO" if g == -1 else f"Grupo {g}"   # nombre legible
    print(f"   {nombre:8s}: {np.sum(grupos == g)} puntos")  # cuántos puntos tiene


# ==============================================================================
#  PASO 7 · EVALUAR: comparar con K-Means
#  K-Means busca grupos REDONDOS, así que con lunas se equivoca.
# ==============================================================================
grupos_kmeans = KMeans(n_clusters=2, n_init=10, random_state=42).fit_predict(X)  # K-Means con 2 grupos sobre los mismos datos

print("\nAsí cambia el resultado según el valor de eps:")  # título
for e in [0.1, 0.2, 0.3, 0.5, 0.8]:                 # varios radios
    g = DBSCAN(eps=e, min_samples=5).fit_predict(X) # DBSCAN con ese radio
    n = len(set(g)) - (1 if -1 in g else 0)         # grupos encontrados
    print(f"   eps = {e}: {n:2d} grupos, {np.sum(g == -1):3d} puntos de ruido")  # resultado


# ==============================================================================
#  PASO 8 · VISUALIZAR
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))  # dos gráficos lado a lado

ax1.scatter(X[:, 0], X[:, 1], c=grupos_kmeans, cmap="coolwarm", s=20)  # puntos coloreados según K-Means
ax1.set_title("K-Means: corta las lunas por la mitad ✗")  # título

colores = np.where(grupos == -1, "black", np.where(grupos == 0, "royalblue", "orangered"))  # negro si ruido; azul si grupo 0; rojo si otro
ax2.scatter(X[:, 0], X[:, 1], c=colores, s=20)      # puntos coloreados según DBSCAN
ax2.scatter([], [], c="black", label="Ruido (-1)")  # punto "vacío" solo para que salga en la leyenda
ax2.legend()                                        # leyenda
ax2.set_title(f"DBSCAN: {num_grupos} lunas + ruido en negro ✓")  # título

for ax in (ax1, ax2):                               # a los dos gráficos...
    ax.grid(alpha=0.3)                              # ...les ponemos cuadrícula
plt.tight_layout()                                  # ajusta márgenes


# ==============================================================================
#  EXPLICACIÓN DEL GRÁFICO EN UN .TXT  (se crea y se abre al ejecutar)
# ==============================================================================
explicacion = f"""EXPLICACIÓN DEL GRÁFICO · 16 DBSCAN
===================================

La ventana tiene DOS gráficos con los MISMOS puntos, agrupados por dos algoritmos distintos.

QUÉ SON LOS PUNTOS
- Son 315 puntos sin etiqueta: dos "lunas" (medias lunas) entrelazadas, más 15 puntos sueltos
  de ruido repartidos al azar.
- Los ejes son las dos coordenadas de cada punto, ya escaladas. No tienen unidades: lo que
  importa es la FORMA de los grupos.

GRÁFICO IZQUIERDO: K-MEANS (2 grupos)
- Cada color es un grupo de K-Means (azul y rojo).
- K-Means solo sabe hacer grupos REDONDOS alrededor de un centro, así que corta las lunas
  con una línea recta por el medio: cada grupo se queda con trozos de las DOS lunas. ✗
- Además, mete los puntos de ruido en algún grupo (no sabe decir "este no es de nadie").

GRÁFICO DERECHO: DBSCAN
- AZUL y ROJO: los grupos que ha encontrado DBSCAN. Cada uno sigue una luna entera,
  aunque tenga forma curva. ✓
- NEGRO: los puntos que DBSCAN ha marcado como RUIDO (etiqueta -1), porque están solos,
  lejos de cualquier zona densa.
- Nadie le dijo cuántos grupos había: lo ha descubierto solo.

RESULTADOS DE ESTA EJECUCIÓN
- Grupos encontrados por DBSCAN: {num_grupos}
- Puntos marcados como ruido: {num_ruido}
"""                                                 # texto con la explicación
ruta_txt = os.path.splitext(os.path.abspath(__file__))[0] + "_explicacion.txt"  # misma carpeta y nombre que este .py + _explicacion.txt
with open(ruta_txt, "w", encoding="utf-8") as archivo:  # crea el .txt
    archivo.write(explicacion)                      # escribe la explicación
print(f"\nExplicación del gráfico guardada en: {ruta_txt}")  # avisamos de dónde está
os.startfile(ruta_txt)                              # abre el .txt en el Bloc de notas (Windows)

plt.show()                                          # muestra el gráfico
