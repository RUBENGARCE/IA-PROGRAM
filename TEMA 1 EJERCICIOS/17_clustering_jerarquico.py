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
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

# ★ ESPECÍFICO DE ESTE MODELO
from sklearn.cluster import AgglomerativeClustering
from scipy.cluster.hierarchy import dendrogram, linkage   # para dibujar el árbol


# ==============================================================================
#  PASO 2 · CONSEGUIR LOS DATOS
# ==============================================================================
habitaciones = pd.DataFrame({
    "habitacion":  ["Salón", "Comedor", "Cocina", "Baño 1", "Baño 2", "Lavadero",
                    "Dormitorio 1", "Dormitorio 2", "Dormitorio 3", "Despacho",
                    "Garaje", "Trastero"],
    "temperatura": [22.5, 22.0, 24.0, 23.5, 23.0, 21.0, 20.0, 19.5, 20.5, 22.0, 14.0, 15.0],
    "humedad":     [45,   46,   60,   75,   72,   70,   50,   48,   52,   44,   55,   58],
    "horas_luz":   [7.0,  5.0,  4.0,  1.5,  1.0,  1.0,  2.0,  2.5,  1.5,  8.0,  0.3,  0.2],
})
print(habitaciones.to_string(index=False))

X = habitaciones[["temperatura", "humedad", "horas_luz"]].values
nombres = habitaciones["habitacion"].values


# ==============================================================================
#  PASO 3 · ESCALAR (para que las 3 columnas pesen lo mismo)
# ==============================================================================
X = StandardScaler().fit_transform(X)


# ==============================================================================
#  PASO 4 · CREAR EL MODELO               ★ ESPECÍFICO DE ESTE MODELO
#  n_clusters = cuántos grupos queremos al final
#  linkage    = cómo mide la distancia entre grupos ("ward" es la más usada:
#               junta los grupos que menos "desordenan" el resultado)
# ==============================================================================
modelo = AgglomerativeClustering(n_clusters=4, linkage="ward")


# ==============================================================================
#  PASO 5 + 6 · ENTRENAR Y OBTENER LOS GRUPOS
# ==============================================================================
grupos = modelo.fit_predict(X)
habitaciones["grupo"] = grupos

print("\nGrupos encontrados:")
for g in sorted(set(grupos)):
    miembros = habitaciones.loc[habitaciones["grupo"] == g, "habitacion"].tolist()
    print(f"   Grupo {g}: {', '.join(miembros)}")
print("\n¿Tiene sentido? Zonas de estar / zonas húmedas / dormitorios / zonas frías.")
print("¡Nadie se lo ha dicho! Solo ha mirado temperatura, humedad y luz.")


# ==============================================================================
#  PASO 7 · EVALUAR: mirar el dendrograma
#  Cuanto más ALTA es la unión, más DIFERENTES son los grupos que junta.
#  Si cortas el árbol con una línea horizontal, cada rama cortada es un grupo.
# ==============================================================================


# ==============================================================================
#  PASO 8 · VISUALIZAR EL DENDROGRAMA
# ==============================================================================
uniones = linkage(X, method="ward")

plt.figure(figsize=(12, 6))
dendrogram(uniones, labels=nombres, leaf_rotation=45, color_threshold=2.5)
plt.axhline(2.5, color="red", linestyle="--", label="Corte -> 4 grupos")
plt.title("Dendrograma: el 'árbol genealógico' de las habitaciones")
plt.ylabel("Distancia (más alto = más diferentes)")
plt.legend()
plt.tight_layout()
plt.show()
