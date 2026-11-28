# ==============================================================================
#  EJEMPLO 12 · SVM (MÁQUINA DE SOPORTE VECTORIAL)
#  Familia: APRENDIZAJE SUPERVISADO -> CLASIFICACIÓN
# ------------------------------------------------------------------------------
#  ¿QUÉ HACE?
#    Lo mismo que el ejemplo 8: ¿HAY QUE REGAR LA PLANTA?
#
#  ¿CÓMO APRENDE?
#    Busca la "CARRETERA MÁS ANCHA" posible que separe los dos grupos.
#    Los puntos que tocan el borde de la carretera se llaman
#    "vectores de soporte" (de ahí el nombre): son los únicos que importan.
#
#  EL TRUCO DEL KERNEL:
#    Si los grupos no se pueden separar con una recta, el kernel "dobla"
#    el espacio para que sí se pueda. El resultado es una frontera CURVA.
#      kernel="linear" -> carretera recta
#      kernel="rbf"    -> carretera curva (la más usada)
#
#  ★ LO ESPECIAL:
#    - Mide distancias, así que ESCALAR es OBLIGATORIO.
#    - Ajustes clave: kernel y C.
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
from sklearn.svm import SVC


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
#  PASO 3 · SEPARAR Y ESCALAR             ★ OBLIGATORIO EN SVM
# ==============================================================================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
escalador = StandardScaler()
X_train = escalador.fit_transform(X_train)
X_test = escalador.transform(X_test)


# ==============================================================================
#  PASO 4 · CREAR EL MODELO               ★ ESPECÍFICO DE ESTE MODELO
#  kernel = forma de la frontera ("linear" recta, "rbf" curva)
#  C      = cuánto castiga los errores.
#           C pequeño -> carretera ancha, permite algún fallo (más prudente)
#           C grande  -> carretera estrecha, intenta no fallar ninguno
# ==============================================================================
modelo = SVC(kernel="rbf", C=1.0)


# ==============================================================================
#  PASO 5 · ENTRENAR
# ==============================================================================
modelo.fit(X_train, y_train)
print(f"De {len(X_train)} puntos, solo {len(modelo.support_)} son 'vectores de soporte'")
print("   (los únicos que importan para dibujar la frontera)")


# ==============================================================================
#  PASO 6 · PREDECIR
# ==============================================================================
predicciones = modelo.predict(X_test)
caso = escalador.transform([[45, 30]])
distancia = modelo.decision_function(caso)[0]   # ★ positivo = REGAR, negativo = NO REGAR
decision = "REGAR" if distancia > 0 else "NO REGAR"
print(f"\nPlanta con humedad 45%, 30°: {decision}")
print(f"   (distancia a la frontera: {distancia:+.2f}; cuanto más lejos de 0, más seguro)")


# ==============================================================================
#  PASO 7 · EVALUAR (y comparar kernel recto vs curvo)
# ==============================================================================
acierto = accuracy_score(y_test, predicciones)
lineal = SVC(kernel="linear").fit(X_train, y_train)
acierto_lineal = accuracy_score(y_test, lineal.predict(X_test))
print(f"\nKernel 'linear' (recta): {acierto_lineal * 100:.1f}%")
print(f"Kernel 'rbf'    (curva): {acierto * 100:.1f}%")


# ==============================================================================
#  PASO 8 · VISUALIZAR: kernel lineal vs rbf
#  Los puntos con círculo negro son los vectores de soporte.
# ==============================================================================
xx, yy = np.meshgrid(np.linspace(0, 100, 200), np.linspace(10, 40, 200))
rejilla = escalador.transform(np.column_stack([xx.ravel(), yy.ravel()]))
X_train_original = escalador.inverse_transform(X_train)

fig, ejes = plt.subplots(1, 2, figsize=(14, 5))
for ax, m, nombre, nota in [(ejes[0], lineal, "linear (recta)", acierto_lineal),
                            (ejes[1], modelo, "rbf (curva)", acierto)]:
    zz = m.decision_function(rejilla).reshape(xx.shape)
    ax.contourf(xx, yy, zz > 0, cmap="RdYlBu_r", alpha=0.3)
    ax.contour(xx, yy, zz, levels=[-1, 0, 1], colors="k", linestyles=["--", "-", "--"])
    ax.scatter(humedad, temperatura, c=y, cmap="RdYlBu_r", s=12)
    sv = X_train_original[m.support_]
    ax.scatter(sv[:, 0], sv[:, 1], facecolors="none", edgecolors="k", s=50, linewidths=0.8)
    ax.set_title(f"SVM kernel {nombre} · acierto {nota * 100:.0f}%")
    ax.set_xlabel("Humedad (%)")
ejes[0].set_ylabel("Temperatura (°C)")
plt.suptitle("Línea continua = frontera · líneas discontinuas = bordes de la 'carretera'")
plt.tight_layout()
plt.show()
