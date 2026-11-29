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
import os                                                # para crear y abrir el .txt con la explicación del gráfico
import numpy as np                                       # cálculos con números
import pandas as pd                                      # tablas de datos (DataFrame)
import matplotlib.pyplot as plt                          # gráficos
from sklearn.model_selection import train_test_split     # separar entrenamiento y prueba
from sklearn.metrics import mean_absolute_error, r2_score  # métricas de regresión
from sklearn.linear_model import LinearRegression        # para comparar

# ★ ESPECÍFICO DE ESTE MODELO
from sklearn.ensemble import RandomForestRegressor       # bosque aleatorio para números


# ==============================================================================
#  PASO 2 · CONSEGUIR LOS DATOS (esta vez en una tabla de pandas)
# ==============================================================================
np.random.seed(42)                                       # semilla: siempre los mismos datos
n = 500                                                  # número de días
datos = pd.DataFrame({                                   # tabla con una columna por dato
    "temperatura": np.random.uniform(-5, 40, n),         # temperatura del día
    "personas": np.random.randint(1, 6, n),              # personas en casa (1 a 5)
    "fin_de_semana": np.random.randint(0, 2, n),         # 0 = laborable, 1 = fin de semana
    "horas_sol": np.random.uniform(0, 12, n),            # horas de sol
})                                                       # fin de la tabla
# Regla oculta (con curvas y mezclas):
datos["consumo"] = (                                     # nueva columna con el consumo
    5.0                                              # consumo base (nevera, router...)
    + 0.03 * (datos["temperatura"] - 20) ** 2        # forma de U con la temperatura
    + 2.0 * datos["personas"]                        # más personas, más consumo
    + 3.0 * datos["fin_de_semana"] * datos["personas"] / 3   # finde en casa
    - 0.4 * datos["horas_sol"]                       # placas solares
    + np.random.normal(0, 1.0, n)                    # ruido
)                                                        # fin de la fórmula
print("Primeras filas de la tabla:")                     # título
print(datos.head().round(1).to_string(index=False))      # 5 primeras filas, 1 decimal, sin el número de fila

X = datos[["temperatura", "personas", "fin_de_semana", "horas_sol"]]  # columnas de entrada
y = datos["consumo"]                                     # columna a predecir


# ==============================================================================
#  PASO 3 · SEPARAR (★ no hace falta escalar)
# ==============================================================================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)  # 75 % / 25 %


# ==============================================================================
#  PASO 4 · CREAR EL MODELO               ★ ESPECÍFICO DE ESTE MODELO
# ==============================================================================
modelo = RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42)  # 200 árboles de hasta 10 niveles
lineal = LinearRegression()                              # regresión lineal para comparar


# ==============================================================================
#  PASO 5 · ENTRENAR
# ==============================================================================
modelo.fit(X_train, y_train)                             # entrena el bosque
lineal.fit(X_train, y_train)                             # entrena la recta


# ==============================================================================
#  PASO 6 · PREDECIR
# ==============================================================================
pred_bosque = modelo.predict(X_test)                     # predicciones del bosque
pred_lineal = lineal.predict(X_test)                     # predicciones de la recta

dia = pd.DataFrame([{"temperatura": 2, "personas": 4, "fin_de_semana": 1, "horas_sol": 3}])  # un día concreto como tabla de 1 fila
print(f"\nUn sábado a 2°, con 4 personas y 3 horas de sol: {modelo.predict(dia)[0]:.1f} kWh")  # predicción


# ==============================================================================
#  PASO 7 · EVALUAR (bosque vs recta)
# ==============================================================================
print("\n                     Error medio    R²")         # cabecera
print(f"Regresión lineal:    {mean_absolute_error(y_test, pred_lineal):5.2f} kWh   {r2_score(y_test, pred_lineal):.2f}")  # notas de la recta
print(f"Random Forest:       {mean_absolute_error(y_test, pred_bosque):5.2f} kWh   {r2_score(y_test, pred_bosque):.2f}")  # notas del bosque

print("\nImportancia de cada dato:")                     # título
for nombre, imp in sorted(zip(X.columns, modelo.feature_importances_), key=lambda t: -t[1]):  # de más a menos importante
    print(f"   {nombre:14s} {'█' * int(imp * 50)} {imp * 100:.0f}%")  # barra de texto


# ==============================================================================
#  PASO 8 · VISUALIZAR: valor real vs predicho
#  Si el modelo fuera perfecto, todos los puntos estarían en la línea roja.
# ==============================================================================
fig, ejes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)  # dos gráficos con el mismo eje vertical
for ax, pred, nombre in [(ejes[0], pred_lineal, "Regresión lineal"),  # izquierda: la recta
                         (ejes[1], pred_bosque, "Random Forest")]:   # derecha: el bosque
    ax.scatter(y_test, pred, alpha=0.6, color="royalblue")  # cada punto: valor real (X) frente a predicho (Y)
    ax.plot([y.min(), y.max()], [y.min(), y.max()], "r--", linewidth=2, label="Predicción perfecta")  # diagonal roja: real = predicho
    ax.set_title(f"{nombre} (R² = {r2_score(y_test, pred):.2f})")  # título con la nota
    ax.set_xlabel("Consumo REAL (kWh)")              # eje horizontal
    ax.grid(alpha=0.3)                               # cuadrícula
    ax.legend()                                      # leyenda
ejes[0].set_ylabel("Consumo PREDICHO (kWh)")             # eje vertical
plt.tight_layout()                                       # ajusta márgenes


# ==============================================================================
#  EXPLICACIÓN DEL GRÁFICO EN UN .TXT  (se crea y se abre al ejecutar)
# ==============================================================================
explicacion = f"""EXPLICACIÓN DEL GRÁFICO · 15 RANDOM FOREST PARA PREDECIR NÚMEROS
================================================================

La ventana tiene DOS gráficos: Regresión lineal (izquierda) y Random Forest (derecha).
Ambos son gráficos "REAL frente a PREDICHO".

EN CADA GRÁFICO
- Eje horizontal: el consumo REAL de cada día de prueba (kWh).
- Eje vertical: el consumo que PREDIJO el modelo para ese día (kWh).
- Cada PUNTO AZUL es un día.
- LÍNEA ROJA discontinua (diagonal): la predicción perfecta, donde predicho = real.
    Un punto ENCIMA de la línea -> el modelo predijo de más.
    Un punto DEBAJO de la línea -> el modelo predijo de menos.
    Cuanto más pegados a la línea, mejor es el modelo.

COMPARACIÓN
- Regresión lineal: los puntos están más dispersos y forman una curva alrededor de la
  diagonal. No puede captar la forma en U de la temperatura (solo sabe sumar rectas).
  Error medio: {mean_absolute_error(y_test, pred_lineal):.2f} kWh | R² = {r2_score(y_test, pred_lineal):.2f}
- Random Forest: los puntos se pegan mucho más a la diagonal porque los árboles captan
  curvas y combinaciones (por ejemplo, fin de semana × personas).
  Error medio: {mean_absolute_error(y_test, pred_bosque):.2f} kWh | R² = {r2_score(y_test, pred_bosque):.2f}
"""                                                      # texto con la explicación
ruta_txt = os.path.splitext(os.path.abspath(__file__))[0] + "_explicacion.txt"  # misma carpeta y nombre que este .py + _explicacion.txt
with open(ruta_txt, "w", encoding="utf-8") as archivo:   # crea el .txt
    archivo.write(explicacion)                           # escribe la explicación
print(f"\nExplicación del gráfico guardada en: {ruta_txt}")  # avisamos de dónde está
os.startfile(ruta_txt)                                   # abre el .txt en el Bloc de notas (Windows)

plt.show()                                               # muestra el gráfico
