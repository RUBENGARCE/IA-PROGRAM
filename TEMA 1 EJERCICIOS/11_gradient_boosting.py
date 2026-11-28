# ==============================================================================
#  EJEMPLO 11 · GRADIENT BOOSTING
#  Familia: APRENDIZAJE SUPERVISADO -> CLASIFICACIÓN
# ------------------------------------------------------------------------------
#  ¿QUÉ HACE?
#    Lo mismo que el ejemplo 8: ¿HAY QUE REGAR LA PLANTA?
#
#  ¿CÓMO APRENDE?
#    También usa muchos árboles, pero EN FILA (no a la vez como Random Forest):
#      Árbol 1: lo intenta.
#      Árbol 2: se fija en lo que falló el 1 e intenta corregirlo.
#      Árbol 3: corrige lo que aún fallan el 1 y el 2...
#    Cada árbol es pequeño y "tonto", pero juntos son muy listos.
#
#  IDEA PARA TONTITOS:
#    Como un examen que corriges, repasas SOLO lo que fallaste, vuelves a
#    hacer el examen, repasas lo que aún fallas... y así 100 veces.
#
#  RANDOM FOREST vs GRADIENT BOOSTING:
#    Random Forest     -> 100 árboles A LA VEZ, votan.
#    Gradient Boosting -> 100 árboles EN FILA, cada uno corrige al anterior.
# ==============================================================================


# ==============================================================================
#  PASO 1 · IMPORTAR LIBRERÍAS
# ==============================================================================
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# ★ ESPECÍFICO DE ESTE MODELO
from sklearn.ensemble import GradientBoostingClassifier


# ==============================================================================
#  PASO 2 · CONSEGUIR LOS DATOS  (los mismos que en los ejemplos 08 a 12)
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
#  PASO 3 · SEPARAR (★ NO hace falta escalar, son árboles)
# ==============================================================================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)


# ==============================================================================
#  PASO 4 · CREAR EL MODELO               ★ ESPECÍFICO DE ESTE MODELO
#  n_estimators  = cuántos árboles en fila
#  learning_rate = cuánto corrige cada árbol (pequeño = más lento pero más fino)
#  max_depth     = tamaño de cada árbol (en boosting se usan árboles pequeños: 2-4)
# ==============================================================================
modelo = GradientBoostingClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=3,
    random_state=42,
)


# ==============================================================================
#  PASO 5 · ENTRENAR
# ==============================================================================
modelo.fit(X_train, y_train)


# ==============================================================================
#  PASO 6 · PREDECIR
# ==============================================================================
predicciones = modelo.predict(X_test)
prob = modelo.predict_proba([[45, 30]])[0, 1]
print(f"Planta con humedad 45%, 30°: probabilidad de regar {prob * 100:.0f}%")


# ==============================================================================
#  PASO 7 · EVALUAR
#  ★ ESPECÍFICO: staged_predict nos deja ver la nota DESPUÉS DE CADA ÁRBOL.
#    Así vemos cómo va mejorando al añadir árboles.
# ==============================================================================
acierto = accuracy_score(y_test, predicciones)
print(f"\nCon 100 árboles acierta el {acierto * 100:.1f}%")

notas = [accuracy_score(y_test, p) * 100 for p in modelo.staged_predict(X_test)]
for n in [1, 5, 10, 25, 50, 100]:
    print(f"   Con {n:3d} árboles: {notas[n - 1]:.1f}%")


# ==============================================================================
#  PASO 8 · VISUALIZAR
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

xx, yy = np.meshgrid(np.linspace(0, 100, 200), np.linspace(10, 40, 200))
zz = modelo.predict_proba(np.column_stack([xx.ravel(), yy.ravel()]))[:, 1].reshape(xx.shape)
ax1.contourf(xx, yy, zz, levels=20, cmap="RdYlBu_r", alpha=0.6)
ax1.scatter(humedad, temperatura, c=y, cmap="RdYlBu_r", edgecolors="k", s=15)
ax1.set_title(f"Gradient Boosting (acierto {acierto * 100:.0f}%)")
ax1.set_xlabel("Humedad (%)")
ax1.set_ylabel("Temperatura (°C)")

ax2.plot(range(1, 101), notas, color="green", linewidth=2)
ax2.set_title("La nota sube a medida que se añaden árboles")
ax2.set_xlabel("Número de árboles")
ax2.set_ylabel("Acierto (%)")
ax2.grid(alpha=0.3)

plt.tight_layout()
plt.show()
