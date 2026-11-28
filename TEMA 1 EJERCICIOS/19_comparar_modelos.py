# ==============================================================================
#  EJEMPLO 19 · COMPARAR MODELOS CON VALIDACIÓN CRUZADA
#  Tema práctico: ¿QUÉ ALGORITMO ES MEJOR PARA MIS DATOS?
# ------------------------------------------------------------------------------
#  ¿QUÉ HACE?
#    Pone a COMPETIR 6 algoritmos con los mismos datos (la planta de los
#    ejemplos 08 a 12) y dice cuál gana.
#
#  ¿QUÉ ES LA VALIDACIÓN CRUZADA?
#    Si examinas al modelo UNA sola vez, la nota depende de la suerte
#    (de qué preguntas le tocaron en el examen). La validación cruzada:
#      1. Parte los datos en 5 trozos.
#      2. Entrena con 4 trozos y examina con el 5º.
#      3. Repite 5 veces, cambiando el trozo de examen.
#      4. Da la MEDIA de las 5 notas (y cuánto varían).
#
#        Vuelta 1: [EXAMEN][entrena][entrena][entrena][entrena]
#        Vuelta 2: [entrena][EXAMEN][entrena][entrena][entrena]
#        ...
#
#  ★ TRUCO: usamos PIPELINES para que los modelos que necesitan escalar
#    lo hagan automáticamente (y bien hecho, dentro de cada vuelta).
# ==============================================================================


# ==============================================================================
#  PASO 1 · IMPORTAR LIBRERÍAS
# ==============================================================================
import time
import numpy as np
import matplotlib.pyplot as plt
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ★ ESPECÍFICO: la validación cruzada
from sklearn.model_selection import cross_val_score

# Los competidores
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC


# ==============================================================================
#  PASO 2 · CONSEGUIR LOS DATOS  (los de la planta, ejemplos 08 a 12)
# ==============================================================================
np.random.seed(42)
humedad = np.random.uniform(0, 100, 400)
temperatura = np.random.uniform(10, 40, 400)
regar = (humedad < 15 + 60 * np.sin((temperatura - 10) / 30 * np.pi)).astype(int)
errores = np.random.rand(400) < 0.03
regar[errores] = 1 - regar[errores]

X = np.column_stack([humedad, temperatura])
y = regar


# ==============================================================================
#  PASO 3 + 4 · PREPARAR LOS COMPETIDORES
#  ★ No separamos train/test a mano: la validación cruzada lo hace sola.
# ==============================================================================
competidores = {
    "Regresión logística": make_pipeline(StandardScaler(), LogisticRegression()),
    "KNN (K=15)":          make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=15)),
    "Árbol de decisión":   DecisionTreeClassifier(max_depth=5, random_state=42),
    "Random Forest":       RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42),
    "Gradient Boosting":   GradientBoostingClassifier(random_state=42),
    "SVM (rbf)":           make_pipeline(StandardScaler(), SVC(kernel="rbf")),
}


# ==============================================================================
#  PASO 5 + 7 · ENTRENAR Y EVALUAR CADA UNO 5 VECES
# ==============================================================================
resultados = {}
print("Modelo                 Notas de las 5 vueltas          Media    Tiempo")
print("-" * 76)
for nombre, modelo in competidores.items():
    inicio = time.time()
    notas = cross_val_score(modelo, X, y, cv=5, scoring="accuracy") * 100
    segundos = time.time() - inicio
    resultados[nombre] = notas
    lista = " ".join(f"{n:4.0f}" for n in notas)
    print(f"{nombre:22s} {lista}     {notas.mean():5.1f}% ±{notas.std():3.1f}  {segundos:5.2f}s")


# ==============================================================================
#  PASO 6 · ¡Y EL GANADOR ES...!
# ==============================================================================
ganador = max(resultados, key=lambda n: resultados[n].mean())
print(f"\n🏆 Ganador: {ganador} con un {resultados[ganador].mean():.1f}% de media")
print("\nOJO: con OTROS datos puede ganar OTRO. Por eso siempre hay que comparar.")
print("     El '±' indica cuánto varía la nota entre vueltas (pequeño = fiable).")


# ==============================================================================
#  PASO 8 · VISUALIZAR
# ==============================================================================
nombres = list(resultados)
medias = [resultados[n].mean() for n in nombres]
desv = [resultados[n].std() for n in nombres]
colores = ["gold" if n == ganador else "steelblue" for n in nombres]

plt.figure(figsize=(11, 5))
plt.barh(nombres, medias, xerr=desv, color=colores, capsize=5)
for i, m in enumerate(medias):
    plt.text(m + 1.5, i, f"{m:.1f}%", va="center")
plt.xlim(70, 102)
plt.title("Comparación de modelos (validación cruzada de 5 vueltas)")
plt.xlabel("Acierto medio (%) · la rayita negra = cuánto varía")
plt.gca().invert_yaxis()
plt.grid(alpha=0.3, axis="x")
plt.tight_layout()
plt.show()
