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
import os                                              # para crear y abrir el .txt con la explicación del gráfico
import numpy as np                                     # cálculos con números
import matplotlib.pyplot as plt                        # gráficos
from sklearn.datasets import load_iris                 # datos de flores famosos (vienen con scikit-learn)

# ★ ESPECÍFICO: PCA necesita que todas las columnas estén en la misma escala
from sklearn.preprocessing import StandardScaler       # herramienta para escalar las columnas

# ★ ESPECÍFICO DE ESTE MODELO
from sklearn.decomposition import PCA                  # el algoritmo PCA


# ==============================================================================
#  PASO 2 · CONSEGUIR LOS DATOS
#  150 flores de 3 especies. De cada una tenemos 4 medidas (en cm).
#  Con 4 columnas NO se puede hacer un gráfico (solo vemos en 2D o 3D).
# ==============================================================================
flores = load_iris()                                   # carga el conjunto de datos Iris
X = flores.data                                        # 150 filas x 4 columnas (las medidas)
especies = flores.target                               # especie de cada flor (0, 1, 2); solo la usamos para COLOREAR el gráfico
nombres_especies = flores.target_names                 # nombres de las especies: setosa, versicolor, virginica
nombres_medidas = ["largo sépalo", "ancho sépalo", "largo pétalo", "ancho pétalo"]  # nombre de cada columna en español

print(f"Datos originales: {X.shape[0]} flores x {X.shape[1]} medidas")  # shape = (filas, columnas)
print("Primera flor:")                                 # título
for nombre, valor in zip(nombres_medidas, X[0]):       # recorre las 4 medidas de la primera flor con su nombre
    print(f"   {nombre:14s} {valor} cm")               # 14s = texto ocupando 14 huecos (para alinear)


# ==============================================================================
#  PASO 3 · PREPARAR: ESCALAR LOS DATOS    ★ ESPECÍFICO DE PCA
#  Si una columna va de 0 a 1000 y otra de 0 a 1, PCA solo "vería" la grande.
#  StandardScaler pone todas con media 0 y la misma "anchura".
# ==============================================================================
escalador = StandardScaler()                           # creamos el escalador
X_escalado = escalador.fit_transform(X)                # calcula media y desviación de cada columna y transforma los datos


# ==============================================================================
#  PASO 4 · CREAR EL MODELO               ★ ESPECÍFICO DE ESTE MODELO
#  n_components = a cuántas columnas queremos reducir
# ==============================================================================
modelo = PCA(n_components=2)                           # queremos quedarnos con 2 columnas


# ==============================================================================
#  PASO 5 + 6 · ENTRENAR Y TRANSFORMAR A LA VEZ
#  .fit_transform(X)  -> aprende el "mejor ángulo" y devuelve los datos nuevos
# ==============================================================================
X_reducido = modelo.fit_transform(X_escalado)          # 150 filas x 2 columnas

print(f"\nDatos reducidos: {X_reducido.shape[0]} flores x {X_reducido.shape[1]} columnas")  # comprobamos el nuevo tamaño
print(f"Primera flor ahora: {X_reducido[0].round(2)}") # la primera flor con sus 2 nuevos valores, redondeados a 2 decimales
print("   (Estas 2 columnas nuevas se llaman 'componentes principales')")  # aclaración


# ==============================================================================
#  PASO 7 · EVALUAR: ¿cuánta información hemos conservado?
#  explained_variance_ratio_ = % de información que guarda cada componente
# ==============================================================================
info = modelo.explained_variance_ratio_                # fracción de información (varianza) de cada componente
print(f"\nComponente 1 guarda el {info[0] * 100:.0f}% de la información")  # en %
print(f"Componente 2 guarda el {info[1] * 100:.0f}% de la información")    # en %
print(f"TOTAL: con 2 columnas conservamos el {info.sum() * 100:.0f}% (¡de 4 a 2 casi gratis!)")  # suma de los dos

# ¿Qué medidas pesan más en cada componente?
print("\nPeso de cada medida en los componentes:")     # título
for nombre, c1, c2 in zip(nombres_medidas, modelo.components_[0], modelo.components_[1]):  # components_ = cuánto aporta cada medida a cada componente
    print(f"   {nombre:14s}  C1: {c1:+.2f}   C2: {c2:+.2f}")  # +.2f = con signo y 2 decimales


# ==============================================================================
#  PASO 8 · VISUALIZAR
#  ¡Ahora sí podemos dibujar las 150 flores en 2D!
#  Los colores (la especie real) NO se usaron para calcular PCA:
#  si salen separados, es que PCA ha conservado lo importante.
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))  # dos gráficos lado a lado

colores = ["royalblue", "orange", "green"]             # un color por especie
for i, nombre in enumerate(nombres_especies):          # para cada especie (i = 0, 1, 2)
    puntos = X_reducido[especies == i]                 # nos quedamos solo con las flores de esa especie
    ax1.scatter(puntos[:, 0], puntos[:, 1], color=colores[i], label=nombre, alpha=0.7)  # las dibujamos con su color
ax1.set_title("150 flores: de 4 medidas a 2 dimensiones")  # título
ax1.set_xlabel(f"Componente 1 ({info[0] * 100:.0f}%)") # eje horizontal con el % de información
ax1.set_ylabel(f"Componente 2 ({info[1] * 100:.0f}%)") # eje vertical con el % de información
ax1.legend()                                           # leyenda
ax1.grid(alpha=0.3)                                    # cuadrícula

ax2.bar(["Componente 1", "Componente 2"], info * 100, color=["purple", "violet"])  # gráfico de barras con el % de cada componente
ax2.set_title("% de información que conserva cada componente")  # título
ax2.set_ylabel("%")                                    # eje vertical
ax2.grid(alpha=0.3, axis="y")                          # cuadrícula solo horizontal

plt.tight_layout()                                     # ajusta márgenes


# ==============================================================================
#  EXPLICACIÓN DEL GRÁFICO EN UN .TXT  (se crea y se abre al ejecutar)
# ==============================================================================
explicacion = f"""EXPLICACIÓN DEL GRÁFICO · 04 REDUCCIÓN DE DIMENSIONES CON PCA
=============================================================

La ventana tiene DOS gráficos.

GRÁFICO IZQUIERDO: LAS 150 FLORES EN 2 DIMENSIONES
- Cada flor tenía 4 medidas (largo y ancho de sépalo y de pétalo). Con 4 columnas
  no se puede dibujar, así que PCA las ha resumido en 2 columnas nuevas.
- Eje horizontal: "Componente 1", la combinación de medidas que más diferencia a las flores.
- Eje vertical: "Componente 2", la segunda combinación más útil.
- Estos ejes NO son centímetros: son puntuaciones calculadas a partir de las 4 medidas.
- Cada punto es una flor, pintada con su especie real:
    azul = setosa, naranja = versicolor, verde = virginica.
- OJO: PCA no conocía las especies. Si los colores salen separados, significa que
  al pasar de 4 a 2 columnas no se ha perdido lo importante.
- Se ve que la setosa queda totalmente aparte; versicolor y virginica están cerca
  y se solapan un poco (son especies más parecidas).

GRÁFICO DERECHO: INFORMACIÓN CONSERVADA
- Cada barra es el % de la información original que guarda cada componente.
- Componente 1: {info[0] * 100:.0f} %
- Componente 2: {info[1] * 100:.0f} %
- Entre los dos conservan el {info.sum() * 100:.0f} % de la información con solo la mitad de columnas.
"""                                                    # texto con la explicación
ruta_txt = os.path.splitext(os.path.abspath(__file__))[0] + "_explicacion.txt"  # misma carpeta y nombre que este .py + _explicacion.txt
with open(ruta_txt, "w", encoding="utf-8") as archivo: # crea el .txt
    archivo.write(explicacion)                         # escribe la explicación
print(f"\nExplicación del gráfico guardada en: {ruta_txt}")  # avisamos de dónde está
os.startfile(ruta_txt)                                 # abre el .txt en el Bloc de notas (Windows)

plt.show()                                             # muestra el gráfico
