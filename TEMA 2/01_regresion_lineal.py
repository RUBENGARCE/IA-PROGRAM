# ==============================================================================
#  EJEMPLO 1 · REGRESIÓN LINEAL
#  Familia: APRENDIZAJE SUPERVISADO -> REGRESIÓN
# ------------------------------------------------------------------------------
#  ¿QUÉ HACE?
#    Predice un NÚMERO. Aquí: el PRECIO de una casa a partir de sus METROS.
#
#  ¿CÓMO APRENDE?
#    Le damos ejemplos con la respuesta correcta (metros -> precio) y busca
#    la LÍNEA RECTA que mejor pasa por todos los puntos:
#           precio = pendiente * metros + corte
#
#  IDEA PARA TONTITOS:
#    Es como dibujar a ojo una recta en una nube de puntos... pero con
#    matemáticas para que sea la mejor recta posible.
# ==============================================================================


# ==============================================================================
#  PASO 1 · IMPORTAR LIBRERÍAS
# ==============================================================================
import numpy as np                                   # cálculos con números
import matplotlib.pyplot as plt                      # gráficos
from sklearn.model_selection import train_test_split # separar datos
from sklearn.metrics import mean_absolute_error, r2_score  # medir aciertos

# ★ ESPECÍFICO DE ESTE MODELO: el algoritmo que vamos a usar
from sklearn.linear_model import LinearRegression


# ==============================================================================
#  PASO 2 · CONSEGUIR LOS DATOS
#  (Inventamos 100 casas. En la vida real vendrían de un Excel/CSV.)
# ==============================================================================
np.random.seed(42)                       # para que siempre salgan los mismos datos

metros = np.random.randint(40, 200, 100)             # casas de 40 a 200 m²
ruido = np.random.normal(0, 15000, 100)              # el mundo real no es perfecto
precio = metros * 2000 + 30000 + ruido               # regla "oculta" + ruido

# X = lo que SABEMOS (entrada)   |   y = lo que queremos PREDECIR (salida)
# scikit-learn quiere X como tabla (filas x columnas), por eso reshape(-1, 1)
X = metros.reshape(-1, 1)
y = precio

print("Primeras 5 casas (metros -> precio):")
for m, p in zip(metros[:5], precio[:5]):
    print(f"   {m:>4} m²  ->  {p:>10,.0f} €")


# ==============================================================================
#  PASO 3 · SEPARAR EN ENTRENAMIENTO Y PRUEBA
#  80% para que aprenda, 20% para examinarle con casas que NUNCA ha visto.
# ==============================================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"\nCasas para entrenar: {len(X_train)}  |  Casas para examinar: {len(X_test)}")


# ==============================================================================
#  PASO 4 · CREAR EL MODELO               ★ ESPECÍFICO DE ESTE MODELO
#  La regresión lineal casi no tiene "ajustes": se crea y listo.
# ==============================================================================
modelo = LinearRegression()


# ==============================================================================
#  PASO 5 · ENTRENAR  (el modelo "aprende")
#  .fit(entradas, respuestas)  -> busca la mejor recta
# ==============================================================================
modelo.fit(X_train, y_train)

# ★ ESPECÍFICO: podemos ver la recta que ha aprendido
pendiente = modelo.coef_[0]
corte = modelo.intercept_
print(f"\nRecta aprendida:  precio = {pendiente:,.0f} * metros + {corte:,.0f}")
print("   (la regla real era 2.000 * metros + 30.000, ¡se acerca mucho!)")


# ==============================================================================
#  PASO 6 · PREDECIR
#  .predict(entradas)  -> devuelve lo que el modelo cree
# ==============================================================================
predicciones = modelo.predict(X_test)

# Predecir una casa nueva de 120 m²
casa_nueva = [[120]]
print(f"\nUna casa de 120 m² costaría unos {modelo.predict(casa_nueva)[0]:,.0f} €")


# ==============================================================================
#  PASO 7 · EVALUAR  (¿lo hace bien?)     ★ ESPECÍFICO DE REGRESIÓN
#  - MAE: de media, ¿cuántos euros se equivoca?  (cuanto MÁS BAJO, mejor)
#  - R² : de 0 a 1, ¿cuánto explica la recta?    (cuanto MÁS CERCA DE 1, mejor)
# ==============================================================================
mae = mean_absolute_error(y_test, predicciones)
r2 = r2_score(y_test, predicciones)
print(f"\nError medio (MAE): {mae:,.0f} €")
print(f"Nota R²:           {r2:.2f}  (1 = perfecto)")


# ==============================================================================
#  PASO 8 · VISUALIZAR
# ==============================================================================
plt.figure(figsize=(8, 5))
plt.scatter(X_train, y_train, color="royalblue", alpha=0.6, label="Casas de entrenamiento")
plt.scatter(X_test, y_test, color="orange", label="Casas de prueba")

linea_x = np.linspace(40, 200, 100).reshape(-1, 1)
plt.plot(linea_x, modelo.predict(linea_x), color="red", linewidth=3, label="Recta aprendida")

plt.title("Regresión lineal: precio según metros")
plt.xlabel("Metros cuadrados")
plt.ylabel("Precio (€)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
