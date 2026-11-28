# ==============================================================================
#  EJEMPLO 9 · K VECINOS MÁS CERCANOS (KNN)
#  Familia: APRENDIZAJE SUPERVISADO -> CLASIFICACIÓN
# ------------------------------------------------------------------------------
#  ¿QUÉ HACE?
#    Lo mismo que el ejemplo 8: ¿HAY QUE REGAR LA PLANTA?
#
#  ¿CÓMO APRENDE?
#    ¡En realidad no aprende nada! Solo GUARDA todos los ejemplos.
#    Cuando llega un dato nuevo, busca los K más parecidos (los "vecinos")
#    y responde lo que diga la MAYORÍA.
#
#  IDEA PARA TONTITOS:
#    "Dime con quién andas y te diré quién eres."
#    Si de tus 5 vecinos, 4 riegan la planta... tú también.
#
#  ★ LO ESPECIAL:
#    - El ajuste clave es K (n_neighbors). Lo probamos con varios valores.
#    - Mide DISTANCIAS, así que ESCALAR es OBLIGATORIO.
# ==============================================================================


# ==============================================================================
#  PASO 1 · IMPORTAR LIBRERÍAS
# ==============================================================================
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

# ★ ESPECÍFICO DE ESTE MODELO
from sklearn.neighbors import KNeighborsClassifier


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
clases = ["NO REGAR", "REGAR"]


# ==============================================================================
#  PASO 3 · SEPARAR Y ESCALAR             ★ OBLIGATORIO EN KNN
#  Sin escalar, la humedad (0-100) pesaría mucho más que la temperatura (10-40)
#  al medir distancias.
# ==============================================================================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
escalador = StandardScaler()
X_train = escalador.fit_transform(X_train)
X_test = escalador.transform(X_test)


# ==============================================================================
#  PASO 4 · CREAR EL MODELO               ★ ESPECÍFICO DE ESTE MODELO
#  Probamos varios K para ver cómo cambia:
#    K = 1  -> se fía de UN solo vecino: muy nervioso, le afecta el ruido
#    K = 15 -> pregunta a muchos: más tranquilo
#    K = 100 -> pregunta a demasiados: se vuelve "vago" y pierde detalle
# ==============================================================================
print("Probando distintos valores de K:")
for k in [1, 5, 15, 50, 100]:
    prueba = KNeighborsClassifier(n_neighbors=k)
    prueba.fit(X_train, y_train)
    print(f"   K = {k:3d}  ->  acierto {accuracy_score(y_test, prueba.predict(X_test)) * 100:.1f}%")

modelo = KNeighborsClassifier(n_neighbors=15)


# ==============================================================================
#  PASO 5 · ENTRENAR  (en KNN solo guarda los datos)
# ==============================================================================
modelo.fit(X_train, y_train)


# ==============================================================================
#  PASO 6 · PREDECIR
# ==============================================================================
predicciones = modelo.predict(X_test)

caso = [[45, 30]]
caso_escalado = escalador.transform(caso)
distancias, indices = modelo.kneighbors(caso_escalado, n_neighbors=5)   # ★ ver los vecinos
votos = y_train[indices[0]]
print(f"\nPlanta con humedad 45% y 30°: sus 5 vecinos más cercanos votan {votos.tolist()}")
print(f"   ({votos.sum()} dicen REGAR, {5 - votos.sum()} dicen NO REGAR)")
print(f"   Con K=15 la respuesta es: {clases[modelo.predict(caso_escalado)[0]]}")


# ==============================================================================
#  PASO 7 · EVALUAR
# ==============================================================================
acierto = accuracy_score(y_test, predicciones)
print(f"\nCon K = 15 acierta el {acierto * 100:.1f}%")


# ==============================================================================
#  PASO 8 · VISUALIZAR: la frontera con K = 1, 15 y 100
# ==============================================================================
xx, yy = np.meshgrid(np.linspace(0, 100, 200), np.linspace(10, 40, 200))
rejilla = escalador.transform(np.column_stack([xx.ravel(), yy.ravel()]))

fig, ejes = plt.subplots(1, 3, figsize=(16, 5))
for ax, k in zip(ejes, [1, 15, 100]):
    m = KNeighborsClassifier(n_neighbors=k).fit(X_train, y_train)
    zz = m.predict(rejilla).reshape(xx.shape)
    ax.contourf(xx, yy, zz, cmap="RdYlBu_r", alpha=0.4)
    ax.scatter(humedad, temperatura, c=y, cmap="RdYlBu_r", edgecolors="k", s=15)
    nota = accuracy_score(y_test, m.predict(X_test)) * 100
    ax.set_title(f"K = {k}  (acierto {nota:.0f}%)")
    ax.set_xlabel("Humedad (%)")
ejes[0].set_ylabel("Temperatura (°C)")
plt.suptitle("KNN: con K pequeño la frontera es nerviosa, con K grande es demasiado simple")
plt.tight_layout()
plt.show()
