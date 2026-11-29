# ==============================================================================
#  EJEMPLO 18 · t-SNE (comparado con PCA)
#  Familia: APRENDIZAJE NO SUPERVISADO -> SIMPLIFICAR / DIBUJAR
# ------------------------------------------------------------------------------
#  ¿QUÉ HACE?
#    Como PCA (ejemplo 4): pasa datos con MUCHAS columnas a 2 para dibujarlos.
#    Aquí: las imágenes de números escritos a mano del ejemplo 7
#    (64 píxeles = 64 columnas) -> 2 columnas.
#
#  ¿EN QUÉ SE DIFERENCIA DE PCA?
#    PCA   -> "pone la linterna" en el mejor ángulo. Rápido, pero solo ve
#             relaciones RECTAS. Los grupos quedan bastante mezclados.
#    t-SNE -> se preocupa de que los puntos que eran VECINOS sigan siendo
#             vecinos en el dibujo. Separa los grupos mucho mejor.
#
#  IDEA PARA TONTITOS:
#    Organizar una boda: t-SNE sienta juntos en la misma mesa a los que se
#    llevan bien, sin importarle dónde quede cada mesa en el salón.
#
#  ★ CUIDADO:
#    - Es LENTO con muchos datos.
#    - Solo sirve para DIBUJAR. La distancia entre grupos en el dibujo
#      no significa nada, y no se puede usar con datos nuevos (.transform).
# ==============================================================================


# ==============================================================================
#  PASO 1 · IMPORTAR LIBRERÍAS
# ==============================================================================
import os                                        # para crear y abrir el .txt con la explicación del gráfico
import numpy as np                               # cálculos con números
import matplotlib.pyplot as plt                  # gráficos
from sklearn.datasets import load_digits         # imágenes de números escritos a mano
from sklearn.preprocessing import StandardScaler # escalador
from sklearn.decomposition import PCA            # para comparar

# ★ ESPECÍFICO DE ESTE MODELO
from sklearn.manifold import TSNE                # el algoritmo t-SNE


# ==============================================================================
#  PASO 2 · CONSEGUIR LOS DATOS
#  Usamos 800 imágenes para que vaya rápido.
# ==============================================================================
digitos = load_digits()                          # carga las imágenes
X = digitos.data[:800]                           # las 800 primeras (64 columnas cada una)
numeros = digitos.target[:800]        # solo para COLOREAR, el modelo no lo ve
print(f"{X.shape[0]} imágenes con {X.shape[1]} columnas cada una")  # tamaño


# ==============================================================================
#  PASO 3 · ESCALAR
# ==============================================================================
X = StandardScaler().fit_transform(X)            # escala los 64 píxeles


# ==============================================================================
#  PASO 4 · CREAR LOS MODELOS             ★ ESPECÍFICO DE ESTE MODELO
#  perplexity = cuántos vecinos tiene en cuenta cada punto (normal: 5 a 50)
# ==============================================================================
pca = PCA(n_components=2)                        # PCA a 2 dimensiones
tsne = TSNE(n_components=2, perplexity=30, random_state=42)  # t-SNE a 2 dimensiones con 30 vecinos


# ==============================================================================
#  PASO 5 + 6 · ENTRENAR Y TRANSFORMAR
# ==============================================================================
print("Calculando PCA...  (instantáneo)")        # aviso
X_pca = pca.fit_transform(X)                     # 800 x 2 con PCA
print("Calculando t-SNE... (puede tardar unos segundos)")  # aviso
X_tsne = tsne.fit_transform(X)                   # 800 x 2 con t-SNE


# ==============================================================================
#  PASO 7 · EVALUAR: a ojo, ¿qué método separa mejor los números?
#  (Los colores son el número real; ninguno de los dos métodos lo sabía.)
# ==============================================================================
print("\nMira el gráfico: en t-SNE cada número forma su propia 'isla'.")  # pista


# ==============================================================================
#  PASO 8 · VISUALIZAR
# ==============================================================================
fig, ejes = plt.subplots(1, 2, figsize=(15, 6))  # dos gráficos lado a lado
for ax, datos, titulo in [(ejes[0], X_pca, "PCA: los números quedan mezclados"),   # izquierda: PCA
                          (ejes[1], X_tsne, "t-SNE: cada número forma una isla")]:  # derecha: t-SNE
    puntos = ax.scatter(datos[:, 0], datos[:, 1], c=numeros, cmap="tab10", s=12)  # cada imagen es un punto coloreado por su número real (10 colores)
    for n in range(10):                        # escribir el número en el centro de su grupo
        cx, cy = np.median(datos[numeros == n], axis=0)  # mediana de las coordenadas de ese número = su "centro"
        ax.text(cx, cy, str(n), fontsize=16, weight="bold",  # escribe el número en negrita
                ha="center", va="center", bbox=dict(facecolor="white", alpha=0.8))  # centrado y con recuadro blanco
    ax.set_title(titulo)                         # título
    ax.set_xticks([])                            # quita los números del eje horizontal (no significan nada)
    ax.set_yticks([])                            # quita los números del eje vertical
fig.colorbar(puntos, ax=ejes, label="Número real")  # barra de colores común a los dos gráficos


# ==============================================================================
#  EXPLICACIÓN DEL GRÁFICO EN UN .TXT  (se crea y se abre al ejecutar)
# ==============================================================================
explicacion = f"""EXPLICACIÓN DEL GRÁFICO · 18 t-SNE (COMPARADO CON PCA)
=====================================================

La ventana tiene DOS gráficos: PCA (izquierda) y t-SNE (derecha).

QUÉ SE ESTÁ DIBUJANDO
- {X.shape[0]} imágenes de números escritos a mano (del 0 al 9). Cada imagen tiene 64 píxeles,
  es decir, 64 columnas: imposible de dibujar tal cual.
- Los dos métodos resumen esas 64 columnas en solo 2, para poder dibujar cada imagen como
  un PUNTO en un plano.
- El COLOR de cada punto es el número real de la imagen (la barra de la derecha dice qué
  color es cada número). Ninguno de los dos métodos conocía estos colores.
- El número grande con recuadro blanco marca el "centro" de cada grupo.
- Los ejes no tienen números porque no significan nada concreto: solo importa qué puntos
  quedan CERCA de cuáles.

GRÁFICO IZQUIERDO: PCA
- Los colores están bastante MEZCLADOS y solapados. PCA solo encuentra combinaciones
  "rectas" de los píxeles y no consigue separar bien los 10 números.

GRÁFICO DERECHO: t-SNE
- Cada número forma su propia "ISLA" de un solo color, bien separada de las demás.
  t-SNE intenta que las imágenes que se parecían sigan juntas en el dibujo.
- Los pocos puntos que caen en la isla de otro color suelen ser números mal escritos o
  ambiguos (un 4 que parece un 9, un 1 que parece un 7...).
- Cuidado: en t-SNE la DISTANCIA ENTRE ISLAS no significa nada. Que la isla del 0 esté lejos
  de la del 6 no quiere decir que sean más diferentes que otros números.
"""                                              # texto con la explicación
ruta_txt = os.path.splitext(os.path.abspath(__file__))[0] + "_explicacion.txt"  # misma carpeta y nombre que este .py + _explicacion.txt
with open(ruta_txt, "w", encoding="utf-8") as archivo:  # crea el .txt
    archivo.write(explicacion)                   # escribe la explicación
print(f"\nExplicación del gráfico guardada en: {ruta_txt}")  # avisamos de dónde está
os.startfile(ruta_txt)                           # abre el .txt en el Bloc de notas (Windows)

plt.show()                                       # muestra el gráfico
