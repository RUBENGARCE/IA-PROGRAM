# ==============================================================================
#  EJEMPLO 14 · REGRESIÓN POLINÓMICA
#  Familia: APRENDIZAJE SUPERVISADO -> REGRESIÓN
# ------------------------------------------------------------------------------
#  ¿QUÉ HACE?
#    Predice un NÚMERO cuando la relación NO es una línea recta.
#    Aquí: el CONSUMO ELÉCTRICO de una casa según la TEMPERATURA de fuera.
#      - Mucho frío  -> calefacción -> consumo ALTO
#      - Temperatura agradable      -> consumo BAJO
#      - Mucho calor -> aire acondicionado -> consumo ALTO
#    Tiene forma de "U". Una recta NUNCA podría dibujar eso.
#
#  ¿CÓMO APRENDE?
#    Truco: inventa columnas nuevas (temperatura², temperatura³...) y luego
#    usa una regresión lineal normal. Con temperatura² ya puede hacer una U.
#
#  ★ LO ESPECIAL:
#    - El ajuste clave es el GRADO (degree):
#        grado 1 = recta
#        grado 2 = curva en U
#        grado 15 = curva loca que pasa por todos los puntos (¡sobreajuste!)
#    - Usamos un PIPELINE: une varios pasos en uno solo.
# ==============================================================================


# ==============================================================================
#  PASO 1 · IMPORTAR LIBRERÍAS
# ==============================================================================
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.linear_model import LinearRegression

# ★ ESPECÍFICO DE ESTE MODELO
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline


# ==============================================================================
#  PASO 2 · CONSEGUIR LOS DATOS
#  30 días: temperatura media del día y consumo de la casa en kWh
#  (Pocos datos a propósito: así se ve muy bien el sobreajuste del grado 15)
# ==============================================================================
np.random.seed(42)
temperatura = np.random.uniform(-5, 40, 30)
consumo = 0.03 * (temperatura - 20) ** 2 + 5 + np.random.normal(0, 2.0, 30)

X = temperatura.reshape(-1, 1)
y = consumo


# ==============================================================================
#  PASO 3 · SEPARAR
# ==============================================================================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.4, random_state=1)


# ==============================================================================
#  PASO 4 · CREAR EL MODELO               ★ ESPECÍFICO DE ESTE MODELO
#  make_pipeline une tres pasos:
#    1) StandardScaler:     escala (si no, 40¹⁵ es un número gigantesco)
#    2) PolynomialFeatures: añade temperatura², temperatura³...
#    3) LinearRegression:   la regresión lineal de siempre
#  Probamos 3 grados distintos para comparar.
# ==============================================================================
def crear_modelo(grado):
    return make_pipeline(StandardScaler(), PolynomialFeatures(degree=grado), LinearRegression())

modelos = {1: crear_modelo(1), 2: crear_modelo(2), 15: crear_modelo(15)}


# ==============================================================================
#  PASO 5 + 7 · ENTRENAR Y EVALUAR CADA GRADO
#  Fíjate en la nota de ENTRENAMIENTO vs la de PRUEBA.
# ==============================================================================
print("Grado | R² entrenamiento | R² prueba | Error medio en prueba")
for grado, modelo in modelos.items():
    modelo.fit(X_train, y_train)
    r2_train = r2_score(y_train, modelo.predict(X_train))
    r2_test = r2_score(y_test, modelo.predict(X_test))
    mae = mean_absolute_error(y_test, modelo.predict(X_test))
    print(f"  {grado:3d} |      {r2_train:5.2f}       |   {r2_test:5.2f}   |   {mae:6.2f} kWh")

print("\n  Grado 1:  la recta no sirve para una U (nota baja en los dos).")
print("  Grado 2:  ¡perfecto! Nota alta en los dos.")
print("  Grado 15: nota PERFECTA en entrenamiento pero horrible en prueba = SOBREAJUSTE.")
print("            (Un R² negativo significa: peor que decir siempre la media.)")


# ==============================================================================
#  PASO 6 · PREDECIR con el bueno (grado 2)
# ==============================================================================
mejor = modelos[2]
print("\nPredicciones con grado 2:")
for t in [0, 20, 35]:
    print(f"   Un día a {t:2d}° la casa gastará unos {mejor.predict([[t]])[0]:.1f} kWh")


# ==============================================================================
#  PASO 8 · VISUALIZAR los tres grados
# ==============================================================================
curva_x = np.linspace(-5, 40, 300).reshape(-1, 1)
fig, ejes = plt.subplots(1, 3, figsize=(16, 5), sharey=True)
for ax, (grado, modelo), color in zip(ejes, modelos.items(), ["gray", "green", "red"]):
    ax.scatter(X_train, y_train, color="royalblue", alpha=0.7, label="Entrenamiento")
    ax.scatter(X_test, y_test, color="orange", label="Prueba")
    ax.plot(curva_x, modelo.predict(curva_x), color=color, linewidth=3)
    ax.set_ylim(0, 25)
    ax.set_title(f"Grado {grado}")
    ax.set_xlabel("Temperatura exterior (°C)")
    ax.grid(alpha=0.3)
ejes[0].set_ylabel("Consumo (kWh)")
ejes[0].legend()
plt.suptitle("Grado 1 = demasiado simple · Grado 2 = justo · Grado 15 = demasiado complejo")
plt.tight_layout()
plt.show()
