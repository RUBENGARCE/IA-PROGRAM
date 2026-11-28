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
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA            # para comparar

# ★ ESPECÍFICO DE ESTE MODELO
from sklearn.manifold import TSNE


# ==============================================================================
#  PASO 2 · CONSEGUIR LOS DATOS
#  Usamos 800 imágenes para que vaya rápido.
# ==============================================================================
digitos = load_digits()
X = digitos.data[:800]
numeros = digitos.target[:800]        # solo para COLOREAR, el modelo no lo ve
print(f"{X.shape[0]} imágenes con {X.shape[1]} columnas cada una")


# ==============================================================================
#  PASO 3 · ESCALAR
# ==============================================================================
X = StandardScaler().fit_transform(X)


# ==============================================================================
#  PASO 4 · CREAR LOS MODELOS             ★ ESPECÍFICO DE ESTE MODELO
#  perplexity = cuántos vecinos tiene en cuenta cada punto (normal: 5 a 50)
# ==============================================================================
pca = PCA(n_components=2)
tsne = TSNE(n_components=2, perplexity=30, random_state=42)


# ==============================================================================
#  PASO 5 + 6 · ENTRENAR Y TRANSFORMAR
# ==============================================================================
print("Calculando PCA...  (instantáneo)")
X_pca = pca.fit_transform(X)
print("Calculando t-SNE... (puede tardar unos segundos)")
X_tsne = tsne.fit_transform(X)


# ==============================================================================
#  PASO 7 · EVALUAR: a ojo, ¿qué método separa mejor los números?
#  (Los colores son el número real; ninguno de los dos métodos lo sabía.)
# ==============================================================================
print("\nMira el gráfico: en t-SNE cada número forma su propia 'isla'.")


# ==============================================================================
#  PASO 8 · VISUALIZAR
# ==============================================================================
fig, ejes = plt.subplots(1, 2, figsize=(15, 6))
for ax, datos, titulo in [(ejes[0], X_pca, "PCA: los números quedan mezclados"),
                          (ejes[1], X_tsne, "t-SNE: cada número forma una isla")]:
    puntos = ax.scatter(datos[:, 0], datos[:, 1], c=numeros, cmap="tab10", s=12)
    for n in range(10):                        # escribir el número en el centro de su grupo
        cx, cy = np.median(datos[numeros == n], axis=0)
        ax.text(cx, cy, str(n), fontsize=16, weight="bold",
                ha="center", va="center", bbox=dict(facecolor="white", alpha=0.8))
    ax.set_title(titulo)
    ax.set_xticks([])
    ax.set_yticks([])
fig.colorbar(puntos, ax=ejes, label="Número real")
plt.show()
