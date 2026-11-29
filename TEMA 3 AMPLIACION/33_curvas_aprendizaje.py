# ==============================================================================
#  EJEMPLO 33 · CURVAS DE APRENDIZAJE Y DE VALIDACIÓN (diagnosticar un modelo)
#  Familia: TRUCOS PRÁCTICOS -> ¿por qué mi modelo va mal?
# ------------------------------------------------------------------------------
#  ¿QUÉ HACE?
#    Responde a las dos preguntas que te harás siempre:
#      1. ¿Me sirve de algo conseguir MÁS DATOS?      -> curva de aprendizaje
#      2. ¿Mi modelo es demasiado simple o demasiado
#         complicado?                                  -> curva de validación
#
#  CÓMO LEER LAS CURVAS:
#    - Las dos líneas BAJAS y juntas  -> SUBAJUSTE (modelo demasiado simple).
#      Solución: modelo más complejo, más columnas. Más datos NO ayuda.
#    - Entrenamiento ALTO y prueba BAJA, separadas -> SOBREAJUSTE.
#      Solución: más datos, regularizar (ejemplo 26), modelo más simple.
#    - Las dos ALTAS y juntas -> ¡bien!
#
#  IDEA PARA TONTITOS:
#    Un alumno que saca un 4 en los apuntes y un 4 en el examen no ha estudiado
#    lo suficiente (subajuste). Uno que saca un 10 en los apuntes y un 4 en el
#    examen se lo ha aprendido de memoria (sobreajuste, ejemplo 21).
#
#  ★ LO ESPECIAL:
#    - learning_curve y validation_curve hacen todo el trabajo.
# ==============================================================================


# ==============================================================================
#  PASO 1 · IMPORTAR LIBRERÍAS
# ==============================================================================
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

# ★ ESPECÍFICO
from sklearn.model_selection import learning_curve, validation_curve, ShuffleSplit


# ==============================================================================
#  PASO 2 · CONSEGUIR LOS DATOS (los números escritos a mano del ejemplo 07)
# ==============================================================================
X, y = load_digits(return_X_y=True)
print(f"{X.shape[0]} imágenes de números del 0 al 9")


# ==============================================================================
#  PASO 3 · PREPARAR: forma de repartir los datos
# ==============================================================================
cv = ShuffleSplit(n_splits=10, test_size=0.2, random_state=0)
tamanos = np.linspace(0.1, 1.0, 8)


# ==============================================================================
#  PASO 4, 5 y 6 · CURVAS DE APRENDIZAJE (¿más datos ayudan?)
# ==============================================================================
modelos = {
    "Naive Bayes (simple)": GaussianNB(),
    "SVM (potente)": SVC(gamma=0.001),
}
curvas = {}
for nombre, m in modelos.items():
    n, train, test = learning_curve(m, X, y, cv=cv, train_sizes=tamanos, n_jobs=-1)
    curvas[nombre] = (n, train.mean(axis=1), test.mean(axis=1))
    print(f"\n{nombre}:")
    for ni, tr, te in zip(n, train.mean(axis=1), test.mean(axis=1)):
        print(f"   con {ni:4d} ejemplos -> apuntes {tr:.2f}   examen {te:.2f}")


# ==============================================================================
#  PASO 7 · CURVA DE VALIDACIÓN (¿qué complejidad es la buena?)
# ==============================================================================
profundidades = np.arange(1, 21)
tr_v, te_v = validation_curve(DecisionTreeClassifier(random_state=0), X, y,
                              param_name="max_depth", param_range=profundidades, cv=5, n_jobs=-1)
mejor = profundidades[np.argmax(te_v.mean(axis=1))]
print(f"\nÁrbol de decisión: la mejor profundidad es {mejor} "
      f"(examen {te_v.mean(axis=1).max():.2f})")
print("   Con poca profundidad -> subajuste. Con mucha -> los apuntes suben, el examen no.")


# ==============================================================================
#  PASO 8 · VISUALIZAR
# ==============================================================================
fig, ejes = plt.subplots(1, 3, figsize=(18, 5))
for ax, (nombre, (n, tr, te)) in zip(ejes[:2], curvas.items()):
    ax.plot(n, tr, "o-", label="entrenamiento (apuntes)")
    ax.plot(n, te, "o-", label="prueba (examen)")
    ax.fill_between(n, te, tr, alpha=0.1)
    ax.set_ylim(0.6, 1.02)
    ax.set_title(f"Curva de aprendizaje · {nombre}")
    ax.set_xlabel("nº de ejemplos de entrenamiento")
    ax.set_ylabel("acierto")
    ax.legend(loc="lower right")

ax = ejes[2]
ax.plot(profundidades, tr_v.mean(axis=1), "o-", label="entrenamiento")
ax.plot(profundidades, te_v.mean(axis=1), "o-", label="prueba")
ax.axvline(mejor, color="gray", ls="--", label=f"mejor = {mejor}")
ax.set_title("Curva de validación · Árbol (max_depth)")
ax.set_xlabel("max_depth (complejidad)")
ax.legend()
plt.tight_layout()
plt.show()
