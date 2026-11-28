# ==============================================================================
#  EJEMPLO 20 · GRIDSEARCH: BUSCAR LOS MEJORES AJUSTES AUTOMÁTICAMENTE
#  Tema práctico: ¿QUÉ VALORES PONGO EN max_depth, n_estimators, C...?
# ------------------------------------------------------------------------------
#  ¿QUÉ HACE?
#    En los ejemplos anteriores elegíamos los ajustes "a ojo" (max_depth=3,
#    K=15...). GridSearch prueba TODAS las combinaciones que le digas y se
#    queda con la mejor, usando validación cruzada (ejemplo 19).
#
#  EJEMPLO:
#    max_depth    en [2, 4, 6, 10, None]   -> 5 opciones
#    n_estimators en [10, 50, 100, 200]    -> 4 opciones
#    Total: 5 x 4 = 20 combinaciones, cada una examinada 5 veces = 100 pruebas.
#
#  IDEA PARA TONTITOS:
#    Como probar todas las combinaciones de temperatura y tiempo del horno
#    hasta que el bizcocho sale perfecto... pero lo hace el ordenador.
#
#  ★ CUIDADO: cuantas más opciones, más tarda (se multiplican).
# ==============================================================================


# ==============================================================================
#  PASO 1 · IMPORTAR LIBRERÍAS
# ==============================================================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier

# ★ ESPECÍFICO DE ESTE EJEMPLO
from sklearn.model_selection import GridSearchCV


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
#  PASO 3 · SEPARAR
#  GridSearch usa SOLO los datos de entrenamiento para elegir.
#  Los de prueba los guardamos para el examen final (que no haga trampas).
# ==============================================================================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)


# ==============================================================================
#  PASO 4 · DEFINIR LA "REJILLA" DE OPCIONES  ★ ESPECÍFICO DE ESTE EJEMPLO
# ==============================================================================
opciones = {
    "max_depth": [2, 4, 6, 10, None],
    "n_estimators": [10, 50, 100, 200],
}
total = len(opciones["max_depth"]) * len(opciones["n_estimators"])
print(f"Vamos a probar {total} combinaciones x 5 vueltas = {total * 5} entrenamientos")

buscador = GridSearchCV(
    RandomForestClassifier(random_state=42),
    param_grid=opciones,
    cv=5,                    # validación cruzada de 5 vueltas
    scoring="accuracy",
    n_jobs=-1,               # usa todos los núcleos del procesador
)


# ==============================================================================
#  PASO 5 · ENTRENAR (aquí prueba todas las combinaciones)
# ==============================================================================
buscador.fit(X_train, y_train)


# ==============================================================================
#  PASO 6 · VER EL RESULTADO
# ==============================================================================
print(f"\n🏆 Mejores ajustes: {buscador.best_params_}")
print(f"   Nota media en validación cruzada: {buscador.best_score_ * 100:.1f}%")

# buscador.best_estimator_ es el modelo YA entrenado con los mejores ajustes
mejor_modelo = buscador.best_estimator_


# ==============================================================================
#  PASO 7 · EXAMEN FINAL con los datos que GridSearch nunca vio
# ==============================================================================
acierto = accuracy_score(y_test, mejor_modelo.predict(X_test))
print(f"   Nota en el examen final:          {acierto * 100:.1f}%")

# Tabla con todas las combinaciones
tabla = pd.DataFrame(buscador.cv_results_)
tabla = tabla[["param_max_depth", "param_n_estimators", "mean_test_score"]]
tabla["param_max_depth"] = tabla["param_max_depth"].astype(str)
tabla["mean_test_score"] = (tabla["mean_test_score"] * 100).round(1)
print("\nTop 5 combinaciones:")
print(tabla.sort_values("mean_test_score", ascending=False).head().to_string(index=False))


# ==============================================================================
#  PASO 8 · VISUALIZAR: mapa de calor de todas las combinaciones
# ==============================================================================
mapa = tabla.pivot(index="param_max_depth", columns="param_n_estimators", values="mean_test_score")
mapa = mapa.loc[["2", "4", "6", "10", "None"]]

plt.figure(figsize=(8, 5))
plt.imshow(mapa.values, cmap="YlGn", aspect="auto")
plt.colorbar(label="Acierto medio (%)")
plt.xticks(range(len(mapa.columns)), mapa.columns)
plt.yticks(range(len(mapa.index)), mapa.index)
for i in range(mapa.shape[0]):
    for j in range(mapa.shape[1]):
        plt.text(j, i, f"{mapa.values[i, j]:.1f}", ha="center", va="center")
plt.xlabel("n_estimators (número de árboles)")
plt.ylabel("max_depth (profundidad)")
plt.title("GridSearch: nota de cada combinación (más verde = mejor)")
plt.tight_layout()
plt.show()
