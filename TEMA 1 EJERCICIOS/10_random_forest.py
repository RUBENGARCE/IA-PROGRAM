# ==============================================================================
#  EJEMPLO 10 · RANDOM FOREST (BOSQUE ALEATORIO)
#  Familia: APRENDIZAJE SUPERVISADO -> CLASIFICACIÓN
# ------------------------------------------------------------------------------
#  ¿QUÉ HACE?
#    Lo mismo que el ejemplo 8: ¿HAY QUE REGAR LA PLANTA?
#
#  ¿CÓMO APRENDE?
#    Crea MUCHOS árboles de decisión (como el del ejemplo 2).
#    Cada árbol se entrena con un trozo distinto de los datos, elegido al azar.
#    Para decidir, TODOS VOTAN y gana la mayoría.
#
#  IDEA PARA TONTITOS:
#    Preguntar a 1 amigo puede salir mal. Preguntar a 100 amigos y hacer
#    caso a la mayoría casi siempre sale bien.
#
#  ★ LO ESPECIAL:
#    - No necesita escalar (los árboles solo comparan "mayor que / menor que").
#    - Te dice QUÉ DATO es más importante (feature_importances_).
#    - Es la mejor opción "por defecto" con datos en tabla.
# ==============================================================================


# ==============================================================================
#  PASO 1 · IMPORTAR LIBRERÍAS
# ==============================================================================
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier          # para comparar

# ★ ESPECÍFICO DE ESTE MODELO
from sklearn.ensemble import RandomForestClassifier


# ==============================================================================
#  PASO 2 · CONSEGUIR LOS DATOS  (los mismos que en los ejemplos 08 a 12)
#  ★ Añadimos una 3ª columna INÚTIL (el número de la maceta) para ver
#    si el bosque se da cuenta de que no sirve para nada.
# ==============================================================================
np.random.seed(42)
humedad = np.random.uniform(0, 100, 400)
temperatura = np.random.uniform(10, 40, 400)
regar = (humedad < 15 + 60 * np.sin((temperatura - 10) / 30 * np.pi)).astype(int)
errores = np.random.rand(400) < 0.03
regar[errores] = 1 - regar[errores]
num_maceta = np.random.randint(1, 50, 400)               # no influye en nada

X = np.column_stack([humedad, temperatura, num_maceta])
y = regar
nombres = ["humedad", "temperatura", "num_maceta"]


# ==============================================================================
#  PASO 3 · SEPARAR (★ NO hace falta escalar)
# ==============================================================================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)


# ==============================================================================
#  PASO 4 · CREAR EL MODELO               ★ ESPECÍFICO DE ESTE MODELO
#  n_estimators = cuántos árboles (más = mejor, pero más lento)
#  max_depth    = cuántas preguntas puede hacer cada árbol (None = sin límite)
#  max_features = cuántas columnas puede mirar cada árbol en cada pregunta
#                 ("sqrt" = solo unas pocas al azar, None = todas)
#                 Con solo 3 columnas va mejor dejarle mirarlas todas.
# ==============================================================================
modelo = RandomForestClassifier(n_estimators=200, max_depth=8, max_features=None, random_state=42)


# ==============================================================================
#  PASO 5 · ENTRENAR
# ==============================================================================
modelo.fit(X_train, y_train)
print(f"El bosque tiene {len(modelo.estimators_)} árboles")


# ==============================================================================
#  PASO 6 · PREDECIR
#  ★ Podemos ver cuántos árboles votan cada cosa
# ==============================================================================
predicciones = modelo.predict(X_test)

caso = np.array([[45, 30, 7]])
votos = [arbol.predict(caso)[0] for arbol in modelo.estimators_]
print(f"\nPlanta con humedad 45%, 30°: {int(sum(votos))} árboles dicen REGAR, "
      f"{len(votos) - int(sum(votos))} dicen NO REGAR")


# ==============================================================================
#  PASO 7 · EVALUAR (y comparar con UN solo árbol)
# ==============================================================================
acierto = accuracy_score(y_test, predicciones)
un_arbol = DecisionTreeClassifier(random_state=42).fit(X_train, y_train)
acierto_arbol = accuracy_score(y_test, un_arbol.predict(X_test))
print(f"\nUn solo árbol acierta: {acierto_arbol * 100:.1f}%")
print(f"El bosque acierta:     {acierto * 100:.1f}%")

# ★ ESPECÍFICO: importancia de cada dato
print("\n¿Qué dato le importa más al bosque?")
for nombre, imp in sorted(zip(nombres, modelo.feature_importances_), key=lambda t: -t[1]):
    print(f"   {nombre:12s} {'█' * int(imp * 50)} {imp * 100:.0f}%")
print("   -> ¡Ha descubierto solo que el número de maceta casi no sirve!")
print("      (no llega a 0 porque, por casualidad, el ruido a veces parece una pista)")


# ==============================================================================
#  PASO 8 · VISUALIZAR
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

xx, yy = np.meshgrid(np.linspace(0, 100, 200), np.linspace(10, 40, 200))
rejilla = np.column_stack([xx.ravel(), yy.ravel(), np.full(xx.size, 25)])
zz = modelo.predict_proba(rejilla)[:, 1].reshape(xx.shape)
ax1.contourf(xx, yy, zz, levels=20, cmap="RdYlBu_r", alpha=0.6)
ax1.scatter(humedad, temperatura, c=y, cmap="RdYlBu_r", edgecolors="k", s=15)
ax1.set_title(f"Random Forest (acierto {acierto * 100:.0f}%)")
ax1.set_xlabel("Humedad (%)")
ax1.set_ylabel("Temperatura (°C)")

ax2.barh(nombres, modelo.feature_importances_ * 100, color=["royalblue", "orange", "gray"])
ax2.set_title("Importancia de cada dato (%)")
ax2.grid(alpha=0.3, axis="x")

plt.tight_layout()
plt.show()
