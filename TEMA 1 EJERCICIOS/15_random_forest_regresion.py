# ==============================================================================
#  EJEMPLO 15 · RANDOM FOREST PARA PREDECIR NÚMEROS
#  Familia: APRENDIZAJE SUPERVISADO -> REGRESIÓN
# ------------------------------------------------------------------------------
#  ¿QUÉ HACE?
#    Predice un NÚMERO usando VARIOS datos de entrada a la vez.
#    Aquí: el CONSUMO de una casa en un día según:
#       temperatura, personas en casa, si es fin de semana y horas de sol.
#
#  ¿CÓMO APRENDE?
#    Igual que el ejemplo 10 (muchos árboles), pero cada árbol da un NÚMERO
#    en vez de una categoría, y el bosque hace la MEDIA de todos.
#
#  ★ LO ESPECIAL:
#    - Funciona bien aunque las relaciones sean curvas y estén mezcladas.
#    - No hace falta escalar.
#    - Lo comparamos con la regresión lineal del ejemplo 1.
# ==============================================================================


# ==============================================================================
#  PASO 1 · IMPORTAR LIBRERÍAS
# ==============================================================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.linear_model import LinearRegression        # para comparar

# ★ ESPECÍFICO DE ESTE MODELO
from sklearn.ensemble import RandomForestRegressor


# ==============================================================================
#  PASO 2 · CONSEGUIR LOS DATOS (esta vez en una tabla de pandas)
# ==============================================================================
np.random.seed(42)
n = 500
datos = pd.DataFrame({
    "temperatura": np.random.uniform(-5, 40, n),
    "personas": np.random.randint(1, 6, n),
    "fin_de_semana": np.random.randint(0, 2, n),
    "horas_sol": np.random.uniform(0, 12, n),
})
# Regla oculta (con curvas y mezclas):
datos["consumo"] = (
    5.0                                              # consumo base (nevera, router...)
    + 0.03 * (datos["temperatura"] - 20) ** 2        # forma de U con la temperatura
    + 2.0 * datos["personas"]                        # más personas, más consumo
    + 3.0 * datos["fin_de_semana"] * datos["personas"] / 3   # finde en casa
    - 0.4 * datos["horas_sol"]                       # placas solares
    + np.random.normal(0, 1.0, n)
)
print("Primeras filas de la tabla:")
print(datos.head().round(1).to_string(index=False))

X = datos[["temperatura", "personas", "fin_de_semana", "horas_sol"]]
y = datos["consumo"]


# ==============================================================================
#  PASO 3 · SEPARAR (★ no hace falta escalar)
# ==============================================================================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)


# ==============================================================================
#  PASO 4 · CREAR EL MODELO               ★ ESPECÍFICO DE ESTE MODELO
# ==============================================================================
modelo = RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42)
lineal = LinearRegression()


# ==============================================================================
#  PASO 5 · ENTRENAR
# ==============================================================================
modelo.fit(X_train, y_train)
lineal.fit(X_train, y_train)


# ==============================================================================
#  PASO 6 · PREDECIR
# ==============================================================================
pred_bosque = modelo.predict(X_test)
pred_lineal = lineal.predict(X_test)

dia = pd.DataFrame([{"temperatura": 2, "personas": 4, "fin_de_semana": 1, "horas_sol": 3}])
print(f"\nUn sábado a 2°, con 4 personas y 3 horas de sol: {modelo.predict(dia)[0]:.1f} kWh")


# ==============================================================================
#  PASO 7 · EVALUAR (bosque vs recta)
# ==============================================================================
print("\n                     Error medio    R²")
print(f"Regresión lineal:    {mean_absolute_error(y_test, pred_lineal):5.2f} kWh   {r2_score(y_test, pred_lineal):.2f}")
print(f"Random Forest:       {mean_absolute_error(y_test, pred_bosque):5.2f} kWh   {r2_score(y_test, pred_bosque):.2f}")

print("\nImportancia de cada dato:")
for nombre, imp in sorted(zip(X.columns, modelo.feature_importances_), key=lambda t: -t[1]):
    print(f"   {nombre:14s} {'█' * int(imp * 50)} {imp * 100:.0f}%")


# ==============================================================================
#  PASO 8 · VISUALIZAR: valor real vs predicho
#  Si el modelo fuera perfecto, todos los puntos estarían en la línea roja.
# ==============================================================================
fig, ejes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
for ax, pred, nombre in [(ejes[0], pred_lineal, "Regresión lineal"),
                         (ejes[1], pred_bosque, "Random Forest")]:
    ax.scatter(y_test, pred, alpha=0.6, color="royalblue")
    ax.plot([y.min(), y.max()], [y.min(), y.max()], "r--", linewidth=2, label="Predicción perfecta")
    ax.set_title(f"{nombre} (R² = {r2_score(y_test, pred):.2f})")
    ax.set_xlabel("Consumo REAL (kWh)")
    ax.grid(alpha=0.3)
    ax.legend()
ejes[0].set_ylabel("Consumo PREDICHO (kWh)")
plt.tight_layout()
plt.show()
