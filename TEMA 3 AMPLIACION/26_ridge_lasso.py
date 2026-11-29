# ==============================================================================
#  EJEMPLO 26 · REGULARIZACIÓN: RIDGE Y LASSO
#  Familia: APRENDIZAJE SUPERVISADO -> REGRESIÓN
# ------------------------------------------------------------------------------
#  ¿QUÉ HACE?
#    Predice el consumo eléctrico de una casa con 30 columnas de datos,
#    pero solo 4 sirven de verdad; las otras 26 son ruido (columnas basura).
#    Con pocos datos, la regresión lineal normal se "lía" y da importancia
#    a la basura. Ridge y Lasso la frenan.
#
#  ¿CÓMO APRENDE?
#    Igual que la regresión lineal, pero añade una MULTA si los coeficientes
#    se hacen grandes:
#       error total = error de predicción + alpha × (tamaño de los coeficientes)
#    - RIDGE (L2): encoge todos los coeficientes, pero ninguno llega a 0.
#    - LASSO (L1): pone a 0 los que no sirven -> ¡elige columnas él solo!
#
#  IDEA PARA TONTITOS:
#    Un estudiante que se lo apunta TODO (incluso lo que el profe dice de
#    fútbol) se lía en el examen. La regularización es decirle:
#    "cada cosa que apuntes te cuesta un euro". Así solo apunta lo importante.
#
#  ★ LO ESPECIAL:
#    - alpha: cuánto se multa. 0 = regresión normal; muy grande = no aprende nada.
#    - Hay que ESCALAR (si no, la multa afecta distinto a cada columna).
#    - RidgeCV / LassoCV buscan el mejor alpha solos.
# ==============================================================================


# ==============================================================================
#  PASO 1 · IMPORTAR LIBRERÍAS
# ==============================================================================
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score

# ★ ESPECÍFICO DE ESTE MODELO
from sklearn.linear_model import LinearRegression, Ridge, Lasso, LassoCV


# ==============================================================================
#  PASO 2 · CONSEGUIR LOS DATOS
#  Solo 70 casas (35 para entrenar) y 30 columnas -> perfecto para sobreajustar.
# ==============================================================================
rng = np.random.default_rng(1)
n = 70
nombres = ["personas", "m2", "temp_exterior", "horas_en_casa"] + [f"basura_{i}" for i in range(1, 27)]
X = rng.normal(0, 1, (n, 30))
consumo = 3 * X[:, 0] + 2 * X[:, 1] - 1.5 * X[:, 2] + 1 * X[:, 3] + rng.normal(0, 1.5, n)
y = consumo


# ==============================================================================
#  PASO 3 · PREPARAR
# ==============================================================================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.5, random_state=1)


# ==============================================================================
#  PASO 4 · CREAR LOS MODELOS         ★ ESPECÍFICO
#  Usamos Pipeline para que escalar + modelo vayan siempre juntos.
# ==============================================================================
modelos = {
    "Lineal normal": make_pipeline(StandardScaler(), LinearRegression()),
    "Ridge (alpha=5)": make_pipeline(StandardScaler(), Ridge(alpha=5)),
    "Lasso (alpha=0.3)": make_pipeline(StandardScaler(), Lasso(alpha=0.3)),
}


# ==============================================================================
#  PASO 5 y 6 · ENTRENAR Y PREDECIR
#  PASO 7 · EVALUAR
# ==============================================================================
print(f"{'Modelo':<20} {'R² apuntes':>11} {'R² examen':>10} {'coef. a 0':>10}")
coeficientes = {}
for nombre, modelo in modelos.items():
    modelo.fit(X_train, y_train)
    r2_train = r2_score(y_train, modelo.predict(X_train))
    r2_test = r2_score(y_test, modelo.predict(X_test))
    coef = modelo[-1].coef_
    coeficientes[nombre] = coef
    print(f"{nombre:<20} {r2_train:11.2f} {r2_test:10.2f} {np.sum(np.abs(coef) < 1e-6):10d}")

print("\nFíjate: la lineal normal saca mejor nota en los apuntes pero PEOR en el examen.")

lasso = modelos["Lasso (alpha=0.3)"][-1]
elegidas = [nombres[i] for i in np.flatnonzero(np.abs(lasso.coef_) > 1e-6)]
print(f"Columnas que Lasso considera útiles: {elegidas}")

# ★ Buscar el mejor alpha automáticamente con validación cruzada
auto = make_pipeline(StandardScaler(), LassoCV(cv=5, random_state=0)).fit(X_train, y_train)
print(f"\nLassoCV elige alpha = {auto[-1].alpha_:.3f} -> R² examen = {r2_score(y_test, auto.predict(X_test)):.2f}")


# ==============================================================================
#  PASO 8 · VISUALIZAR
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17, 5))

pos = np.arange(30)
ancho = 0.28
for i, (nombre, coef) in enumerate(coeficientes.items()):
    ax1.bar(pos + (i - 1) * ancho, coef, ancho, label=nombre)
ax1.set_xticks(pos)
ax1.set_xticklabels(nombres, rotation=90)
ax1.axvline(3.5, color="gray", ls="--")
ax1.set_title("Coeficientes: a la izquierda las 4 útiles, a la derecha basura")
ax1.legend()

alphas = np.logspace(-3, 1, 60)
caminos = []
for a in alphas:
    m = make_pipeline(StandardScaler(), Lasso(alpha=a, max_iter=10000)).fit(X_train, y_train)
    caminos.append(m[-1].coef_)
caminos = np.array(caminos)
for j in range(30):
    ax2.plot(alphas, caminos[:, j], color="C0" if j < 4 else "lightgray")
ax2.set_xscale("log")
ax2.set_xlabel("alpha (fuerza de la multa)")
ax2.set_ylabel("coeficiente")
ax2.set_title("Lasso: al subir alpha, la basura (gris) se va a 0 primero")

plt.tight_layout()
plt.show()
