# ==============================================================================
#  EJEMPLO 29 · HISTGRADIENTBOOSTING (el boosting moderno y rápido)
#  Familia: APRENDIZAJE SUPERVISADO -> REGRESIÓN (y clasificación)
# ------------------------------------------------------------------------------
#  ¿QUÉ HACE?
#    Predice el consumo eléctrico de una casa por hora (kWh) según la hora,
#    el día de la semana, la temperatura y si hay gente en casa.
#
#  ¿CÓMO APRENDE?
#    Como el Gradient Boosting del ejemplo 11 (árboles en fila que corrigen
#    los errores del anterior), pero:
#      - agrupa los valores en "cajitas" (histogramas) -> MUCHO más rápido
#      - acepta huecos (NaN) sin rellenarlos
#      - early_stopping: deja de añadir árboles cuando ya no mejora
#    Es la versión de scikit-learn de XGBoost / LightGBM, los modelos que
#    más competiciones de datos en tabla ganan.
#
#  IDEA PARA TONTITOS:
#    Un grupo de alumnos hace un examen por turnos. El primero responde, el
#    segundo SOLO repasa las preguntas que el primero falló, el tercero las
#    que siguen mal… Al final, juntando a todos, casi no hay fallos.
#
#  ★ LO ESPECIAL:
#    - learning_rate, max_iter, max_leaf_nodes: los ajustes clave.
#    - permutation_importance: qué columna importa más (sirve para CUALQUIER modelo).
# ==============================================================================


# ==============================================================================
#  PASO 1 · IMPORTAR LIBRERÍAS
# ==============================================================================
import time
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

# ★ ESPECÍFICO DE ESTE MODELO
from sklearn.ensemble import HistGradientBoostingRegressor


# ==============================================================================
#  PASO 2 · CONSEGUIR LOS DATOS (un año de lecturas horarias simuladas)
# ==============================================================================
rng = np.random.default_rng(11)
n = 8760
hora = np.tile(np.arange(24), n // 24)
dia_semana = np.repeat(np.arange(365) % 7, 24)
dia_anio = np.repeat(np.arange(365), 24)
temperatura = 17 + 9 * np.sin((dia_anio - 110) / 365 * 2 * np.pi) + 5 * np.sin((hora - 9) / 24 * 2 * np.pi) \
              + rng.normal(0, 2, n)
gente_en_casa = ((hora >= 19) | (hora <= 8) | (dia_semana >= 5)).astype(int)

consumo = (0.25
           + 0.6 * gente_en_casa
           + 0.05 * np.clip(18 - temperatura, 0, None) ** 1.3     # calefacción
           + 0.06 * np.clip(temperatura - 25, 0, None) ** 1.4     # aire acondicionado
           + 0.5 * ((hora >= 20) & (hora <= 22))                  # cenas, tele…
           + rng.normal(0, 0.12, n)).clip(0.1)

X = np.column_stack([hora, dia_semana, temperatura, gente_en_casa])
nombres = ["hora", "día_semana", "temperatura", "gente_en_casa"]
y = consumo
X[rng.random(n) < 0.03, 2] = np.nan        # el sensor de temperatura falla a veces
print(f"{n} horas de datos  ·  {np.isnan(X[:, 2]).sum()} lecturas de temperatura vacías")


# ==============================================================================
#  PASO 3 · PREPARAR (¡no hace falta escalar ni rellenar huecos!)
# ==============================================================================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)


# ==============================================================================
#  PASO 4 · CREAR EL MODELO            ★ ESPECÍFICO
# ==============================================================================
modelo = HistGradientBoostingRegressor(
    learning_rate=0.1,        # ★ paso de cada árbol (más bajo = más árboles, más fino)
    max_iter=500,             # ★ número máximo de árboles
    max_leaf_nodes=31,        # ★ complejidad de cada árbol
    early_stopping=True,      # ★ para solo cuando deja de mejorar
    validation_fraction=0.1,
    random_state=0,
)


# ==============================================================================
#  PASO 5 · ENTRENAR
# ==============================================================================
t0 = time.perf_counter()
modelo.fit(X_train, y_train)
print(f"Entrenado en {time.perf_counter() - t0:.2f} s usando {modelo.n_iter_} árboles "
      f"(de un máximo de 500: early stopping)")


# ==============================================================================
#  PASO 6 · PREDECIR
# ==============================================================================
caso = np.array([[21, 2, 5.0, 1]])     # miércoles a las 21 h, 5 °C, gente en casa
print(f"Miércoles 21 h con 5 °C y gente en casa -> {modelo.predict(caso)[0]:.2f} kWh")


# ==============================================================================
#  PASO 7 · EVALUAR Y COMPARAR
# ==============================================================================
print(f"\n{'Modelo':<24} {'MAE (kWh)':>10} {'R²':>6} {'tiempo':>8}")
X_train_lleno = np.where(np.isnan(X_train), np.nanmean(X_train, axis=0), X_train)
X_test_lleno = np.where(np.isnan(X_test), np.nanmean(X_train, axis=0), X_test)
for nombre, m, xtr, xte in [
    ("Regresión lineal", LinearRegression(), X_train_lleno, X_test_lleno),
    ("Random Forest", RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=0), X_train_lleno, X_test_lleno),
    ("HistGradientBoosting", modelo, X_train, X_test),
]:
    t0 = time.perf_counter()
    m.fit(xtr, y_train)
    p = m.predict(xte)
    print(f"{nombre:<24} {mean_absolute_error(y_test, p):10.3f} {r2_score(y_test, p):6.2f} "
          f"{time.perf_counter() - t0:7.2f}s")

imp = permutation_importance(modelo, X_test, y_test, n_repeats=5, random_state=0)
print("\nImportancia por permutación (cuánto empeora si desordeno esa columna):")
for i in np.argsort(-imp.importances_mean):
    print(f"   {nombres[i]:<15} {imp.importances_mean[i]:.3f}")


# ==============================================================================
#  PASO 8 · VISUALIZAR
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
semana = slice(24 * 14, 24 * 21)
X_semana = np.column_stack([hora[semana], dia_semana[semana], temperatura[semana], gente_en_casa[semana]])
ax1.plot(consumo[semana], label="real")
ax1.plot(modelo.predict(X_semana), label="predicho", alpha=0.8)
ax1.set_title("Una semana de enero: real vs predicho")
ax1.set_xlabel("hora de la semana")
ax1.set_ylabel("kWh")
ax1.legend()

ax2.plot(modelo.train_score_, label="entrenamiento")
ax2.plot(modelo.validation_score_, label="validación")
ax2.set_title("Puntuación al ir añadiendo árboles (early stopping)")
ax2.set_xlabel("número de árboles")
ax2.legend()
plt.tight_layout()
plt.show()
