# ==============================================================================
#  EJEMPLO 4 · REDUCCIÓN DE DIMENSIONES CON PCA
#  Familia: APRENDIZAJE NO SUPERVISADO -> SIMPLIFICAR DATOS
# ------------------------------------------------------------------------------
#  ¿QUÉ HACE?
#    Convierte datos con MUCHAS columnas en datos con POCAS columnas,
#    perdiendo la menor información posible.
#    Aquí: flores con 4 medidas  ->  las resumimos en 2 para poder DIBUJARLAS.
#
#  IDEA PARA TONTITOS:
#    Es como la SOMBRA de un objeto 3D en la pared: pasa de 3D a 2D, pero si
#    pones la linterna en el ángulo correcto, sigues reconociendo el objeto.
#    PCA busca el "mejor ángulo de linterna".
#
#  ★ DIFERENCIA CON LOS DEMÁS:
#    - No predice nada. TRANSFORMA los datos.
#    - Usa .fit_transform(X) en vez de .fit() + .predict()
#    - Se suele usar ANTES de otro modelo, o para visualizar.
# ==============================================================================


# ==============================================================================
#  PASO 1 · IMPORTAR LIBRERÍAS
# ==============================================================================
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris                 # datos de flores famosos

# ★ ESPECÍFICO: PCA necesita que todas las columnas estén en la misma escala
from sklearn.preprocessing import StandardScaler

# ★ ESPECÍFICO DE ESTE MODELO
from sklearn.decomposition import PCA


# ==============================================================================
#  PASO 2 · CONSEGUIR LOS DATOS
#  150 flores de 3 especies. De cada una tenemos 4 medidas (en cm).
#  Con 4 columnas NO se puede hacer un gráfico (solo vemos en 2D o 3D).
# ==============================================================================
flores = load_iris()
X = flores.data                    # 150 filas x 4 columnas
especies = flores.target           # solo lo usamos para COLOREAR el gráfico
nombres_especies = flores.target_names
nombres_medidas = ["largo sépalo", "ancho sépalo", "largo pétalo", "ancho pétalo"]

print(f"Datos originales: {X.shape[0]} flores x {X.shape[1]} medidas")
print("Primera flor:")
for nombre, valor in zip(nombres_medidas, X[0]):
    print(f"   {nombre:14s} {valor} cm")


# ==============================================================================
#  PASO 3 · PREPARAR: ESCALAR LOS DATOS    ★ ESPECÍFICO DE PCA
#  Si una columna va de 0 a 1000 y otra de 0 a 1, PCA solo "vería" la grande.
#  StandardScaler pone todas con media 0 y la misma "anchura".
# ==============================================================================
escalador = StandardScaler()
X_escalado = escalador.fit_transform(X)


# ==============================================================================
#  PASO 4 · CREAR EL MODELO               ★ ESPECÍFICO DE ESTE MODELO
#  n_components = a cuántas columnas queremos reducir
# ==============================================================================
modelo = PCA(n_components=2)


# ==============================================================================
#  PASO 5 + 6 · ENTRENAR Y TRANSFORMAR A LA VEZ
#  .fit_transform(X)  -> aprende el "mejor ángulo" y devuelve los datos nuevos
# ==============================================================================
X_reducido = modelo.fit_transform(X_escalado)

print(f"\nDatos reducidos: {X_reducido.shape[0]} flores x {X_reducido.shape[1]} columnas")
print(f"Primera flor ahora: {X_reducido[0].round(2)}")
print("   (Estas 2 columnas nuevas se llaman 'componentes principales')")


# ==============================================================================
#  PASO 7 · EVALUAR: ¿cuánta información hemos conservado?
#  explained_variance_ratio_ = % de información que guarda cada componente
# ==============================================================================
info = modelo.explained_variance_ratio_
print(f"\nComponente 1 guarda el {info[0] * 100:.0f}% de la información")
print(f"Componente 2 guarda el {info[1] * 100:.0f}% de la información")
print(f"TOTAL: con 2 columnas conservamos el {info.sum() * 100:.0f}% (¡de 4 a 2 casi gratis!)")

# ¿Qué medidas pesan más en cada componente?
print("\nPeso de cada medida en los componentes:")
for nombre, c1, c2 in zip(nombres_medidas, modelo.components_[0], modelo.components_[1]):
    print(f"   {nombre:14s}  C1: {c1:+.2f}   C2: {c2:+.2f}")


# ==============================================================================
#  PASO 8 · VISUALIZAR
#  ¡Ahora sí podemos dibujar las 150 flores en 2D!
#  Los colores (la especie real) NO se usaron para calcular PCA:
#  si salen separados, es que PCA ha conservado lo importante.
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

colores = ["royalblue", "orange", "green"]
for i, nombre in enumerate(nombres_especies):
    puntos = X_reducido[especies == i]
    ax1.scatter(puntos[:, 0], puntos[:, 1], color=colores[i], label=nombre, alpha=0.7)
ax1.set_title("150 flores: de 4 medidas a 2 dimensiones")
ax1.set_xlabel(f"Componente 1 ({info[0] * 100:.0f}%)")
ax1.set_ylabel(f"Componente 2 ({info[1] * 100:.0f}%)")
ax1.legend()
ax1.grid(alpha=0.3)

ax2.bar(["Componente 1", "Componente 2"], info * 100, color=["purple", "violet"])
ax2.set_title("% de información que conserva cada componente")
ax2.set_ylabel("%")
ax2.grid(alpha=0.3, axis="y")

plt.tight_layout()
plt.show()
