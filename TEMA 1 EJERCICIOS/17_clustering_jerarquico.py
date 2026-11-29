# ==============================================================================
#  EJEMPLO 17 · CLUSTERING JERÁRQUICO
#  Familia: APRENDIZAJE NO SUPERVISADO -> AGRUPAR
# ------------------------------------------------------------------------------
#  ¿QUÉ HACE?
#    Agrupa datos formando un "ÁRBOL GENEALÓGICO" (se llama DENDROGRAMA).
#    Aquí: 12 habitaciones de una casa domótica según su temperatura media,
#    su humedad y las horas de luz encendida al día.
#
#  ¿CÓMO APRENDE?
#    1. Al principio, cada habitación es un grupo ella sola.
#    2. Junta las DOS más parecidas.
#    3. Vuelve a juntar los dos grupos más parecidos.
#    4. Repite hasta que todo es un solo grupo.
#    El dibujo de todas esas uniones es el dendrograma.
#
#  ★ LO ESPECIAL:
#    - Puedes decidir cuántos grupos quieres DESPUÉS, mirando el árbol
#      ("cortándolo" a una altura).
#    - Funciona mejor con pocos datos (decenas o cientos, no millones).
# ==============================================================================


# ==============================================================================
#  PASO 1 · IMPORTAR LIBRERÍAS
# ==============================================================================
import os                                                 # para crear y abrir el .txt con la explicación del gráfico
import numpy as np                                        # cálculos con números
import pandas as pd                                       # tablas de datos
import matplotlib.pyplot as plt                           # gráficos
from sklearn.preprocessing import StandardScaler          # escalador

# ★ ESPECÍFICO DE ESTE MODELO
from sklearn.cluster import AgglomerativeClustering       # clustering jerárquico de scikit-learn
from scipy.cluster.hierarchy import dendrogram, linkage   # para dibujar el árbol


# ==============================================================================
#  PASO 2 · CONSEGUIR LOS DATOS
# ==============================================================================
habitaciones = pd.DataFrame({                             # tabla con una fila por habitación
    "habitacion":  ["Salón", "Comedor", "Cocina", "Baño 1", "Baño 2", "Lavadero",
                    "Dormitorio 1", "Dormitorio 2", "Dormitorio 3", "Despacho",
                    "Garaje", "Trastero"],                # nombres de las 12 habitaciones
    "temperatura": [22.5, 22.0, 24.0, 23.5, 23.0, 21.0, 20.0, 19.5, 20.5, 22.0, 14.0, 15.0],  # temperatura media (°C)
    "humedad":     [45,   46,   60,   75,   72,   70,   50,   48,   52,   44,   55,   58],    # humedad media (%)
    "horas_luz":   [7.0,  5.0,  4.0,  1.5,  1.0,  1.0,  2.0,  2.5,  1.5,  8.0,  0.3,  0.2],  # horas de luz encendida al día
})                                                        # fin de la tabla
print(habitaciones.to_string(index=False))                # mostramos la tabla completa sin el número de fila

X = habitaciones[["temperatura", "humedad", "horas_luz"]].values  # las 3 columnas numéricas como array de numpy
nombres = habitaciones["habitacion"].values               # los nombres como array (para las etiquetas del gráfico)


# ==============================================================================
#  PASO 3 · ESCALAR (para que las 3 columnas pesen lo mismo)
# ==============================================================================
X = StandardScaler().fit_transform(X)                     # escala las 3 columnas


# ==============================================================================
#  PASO 4 · CREAR EL MODELO               ★ ESPECÍFICO DE ESTE MODELO
#  n_clusters = cuántos grupos queremos al final
#  linkage    = cómo mide la distancia entre grupos ("ward" es la más usada:
#               junta los grupos que menos "desordenan" el resultado)
# ==============================================================================
modelo = AgglomerativeClustering(n_clusters=4, linkage="ward")  # 4 grupos finales, método ward


# ==============================================================================
#  PASO 5 + 6 · ENTRENAR Y OBTENER LOS GRUPOS
# ==============================================================================
grupos = modelo.fit_predict(X)                            # grupo de cada habitación (0 a 3)
habitaciones["grupo"] = grupos                            # lo añadimos como columna nueva a la tabla

print("\nGrupos encontrados:")                            # título
for g in sorted(set(grupos)):                             # recorremos cada grupo
    miembros = habitaciones.loc[habitaciones["grupo"] == g, "habitacion"].tolist()  # .loc[filas, columna]: nombres de las habitaciones de ese grupo
    print(f"   Grupo {g}: {', '.join(miembros)}")         # los mostramos separados por comas
print("\n¿Tiene sentido? Zonas de estar / zonas húmedas / dormitorios / zonas frías.")  # interpretación
print("¡Nadie se lo ha dicho! Solo ha mirado temperatura, humedad y luz.")              # aclaración


# ==============================================================================
#  PASO 7 · EVALUAR: mirar el dendrograma
#  Cuanto más ALTA es la unión, más DIFERENTES son los grupos que junta.
#  Si cortas el árbol con una línea horizontal, cada rama cortada es un grupo.
# ==============================================================================


# ==============================================================================
#  PASO 8 · VISUALIZAR EL DENDROGRAMA
# ==============================================================================
uniones = linkage(X, method="ward")                       # calcula todas las uniones paso a paso (con scipy)

plt.figure(figsize=(12, 6))                               # ventana de 12 x 6
dendrogram(uniones, labels=nombres, leaf_rotation=45, color_threshold=2.5)  # dibuja el árbol; nombres girados 45°; colorea las ramas por debajo de 2.5
plt.axhline(2.5, color="red", linestyle="--", label="Corte -> 4 grupos")  # línea horizontal roja donde "cortamos"
plt.title("Dendrograma: el 'árbol genealógico' de las habitaciones")  # título
plt.ylabel("Distancia (más alto = más diferentes)")       # eje vertical
plt.legend()                                              # leyenda
plt.tight_layout()                                        # ajusta márgenes


# ==============================================================================
#  EXPLICACIÓN DEL GRÁFICO EN UN .TXT  (se crea y se abre al ejecutar)
# ==============================================================================
lista_grupos = "".join(                                   # una línea por grupo con sus habitaciones
    f"- Grupo {g}: {', '.join(habitaciones.loc[habitaciones['grupo'] == g, 'habitacion'])}\n"
    for g in sorted(set(grupos))
)
explicacion = f"""EXPLICACIÓN DEL GRÁFICO · 17 CLUSTERING JERÁRQUICO (DENDROGRAMA)
================================================================

¿QUÉ SE VE?
- Un DENDROGRAMA: un "árbol genealógico" puesto del revés, con las hojas abajo.
- Abajo (eje horizontal): las 12 habitaciones, que son las "hojas" del árbol.
- Eje vertical: la DISTANCIA a la que se unen. Cuanto más ARRIBA se une una rama, más
  DIFERENTES son las habitaciones (o grupos) que junta.
- Cada línea en forma de "U" invertida es una UNIÓN: junta dos habitaciones o dos grupos.
- La línea ROJA discontinua es el CORTE. Si "cortas" el árbol a esa altura, cada rama
  que atraviesa la línea es un grupo. Aquí salen 4 grupos.
- Las ramas que quedan por debajo del corte tienen el mismo color: son el mismo grupo.

¿CÓMO SE LEE?
- Uniones muy bajas = habitaciones casi iguales (por ejemplo, los dos baños, o los
  dormitorios entre sí).
- La unión más alta del todo junta grupos muy distintos (por ejemplo, garaje y trastero,
  que son fríos y casi sin luz, con el resto de la casa).
- Si movieras la línea roja más arriba saldrían menos grupos; más abajo, más grupos.
  Esa es la ventaja de este método: eliges cuántos grupos quieres DESPUÉS de mirar el árbol.

GRUPOS DE ESTA EJECUCIÓN (corte en 4 grupos)
{lista_grupos}"""                                         # texto con la explicación
ruta_txt = os.path.splitext(os.path.abspath(__file__))[0] + "_explicacion.txt"  # misma carpeta y nombre que este .py + _explicacion.txt
with open(ruta_txt, "w", encoding="utf-8") as archivo:    # crea el .txt
    archivo.write(explicacion)                            # escribe la explicación
print(f"\nExplicación del gráfico guardada en: {ruta_txt}")  # avisamos de dónde está
os.startfile(ruta_txt)                                    # abre el .txt en el Bloc de notas (Windows)

plt.show()                                                # muestra el gráfico
