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
import os                                       # para crear y abrir el .txt con la explicación del gráfico
import numpy as np                              # cálculos con números
import matplotlib.pyplot as plt                 # gráficos
from sklearn.datasets import load_digits        # imágenes de números escritos a mano
from sklearn.naive_bayes import GaussianNB      # modelo sencillo
from sklearn.svm import SVC                     # modelo potente
from sklearn.tree import DecisionTreeClassifier # árbol (para la curva de validación)

# ★ ESPECÍFICO
from sklearn.model_selection import learning_curve, validation_curve, ShuffleSplit  # curvas y forma de repartir


# ==============================================================================
#  PASO 2 · CONSEGUIR LOS DATOS (los números escritos a mano del ejemplo 07)
# ==============================================================================
X, y = load_digits(return_X_y=True)             # carga directamente X (píxeles) e y (número real)
print(f"{X.shape[0]} imágenes de números del 0 al 9")  # tamaño


# ==============================================================================
#  PASO 3 · PREPARAR: forma de repartir los datos
# ==============================================================================
cv = ShuffleSplit(n_splits=10, test_size=0.2, random_state=0)  # 10 repartos al azar, 20 % para prueba en cada uno
tamanos = np.linspace(0.1, 1.0, 8)              # 8 tamaños de entrenamiento: del 10 % al 100 % de los datos disponibles


# ==============================================================================
#  PASO 4, 5 y 6 · CURVAS DE APRENDIZAJE (¿más datos ayudan?)
# ==============================================================================
modelos = {                                     # los dos modelos a estudiar
    "Naive Bayes (simple)": GaussianNB(),       # simple
    "SVM (potente)": SVC(gamma=0.001),          # potente
}                                               # fin
curvas = {}                                     # nombre -> (tamaños, nota apuntes, nota examen)
for nombre, m in modelos.items():               # para cada modelo...
    n, train, test = learning_curve(m, X, y, cv=cv, train_sizes=tamanos, n_jobs=-1)  # ...entrena con cada tamaño y mide las dos notas
    curvas[nombre] = (n, train.mean(axis=1), test.mean(axis=1))  # media de los 10 repartos
    print(f"\n{nombre}:")                       # título
    for ni, tr, te in zip(n, train.mean(axis=1), test.mean(axis=1)):  # para cada tamaño
        print(f"   con {ni:4d} ejemplos -> apuntes {tr:.2f}   examen {te:.2f}")  # notas


# ==============================================================================
#  PASO 7 · CURVA DE VALIDACIÓN (¿qué complejidad es la buena?)
# ==============================================================================
profundidades = np.arange(1, 21)                # profundidades de 1 a 20
tr_v, te_v = validation_curve(DecisionTreeClassifier(random_state=0), X, y,  # árbol con cada profundidad
                              param_name="max_depth", param_range=profundidades, cv=5, n_jobs=-1)  # 5 vueltas de validación cruzada
mejor = profundidades[np.argmax(te_v.mean(axis=1))]  # la profundidad con mejor nota en prueba
print(f"\nÁrbol de decisión: la mejor profundidad es {mejor} "
      f"(examen {te_v.mean(axis=1).max():.2f})")  # resultado
print("   Con poca profundidad -> subajuste. Con mucha -> los apuntes suben, el examen no.")  # interpretación


# ==============================================================================
#  PASO 8 · VISUALIZAR
# ==============================================================================
fig, ejes = plt.subplots(1, 3, figsize=(18, 5)) # tres gráficos en fila
for ax, (nombre, (n, tr, te)) in zip(ejes[:2], curvas.items()):  # los dos primeros: curvas de aprendizaje
    ax.plot(n, tr, "o-", label="entrenamiento (apuntes)")  # nota con los datos de entrenamiento
    ax.plot(n, te, "o-", label="prueba (examen)")          # nota con los datos de prueba
    ax.fill_between(n, te, tr, alpha=0.1)       # sombrea el hueco entre las dos líneas
    ax.set_ylim(0.6, 1.02)                      # eje vertical de 0,6 a 1,02
    ax.set_title(f"Curva de aprendizaje · {nombre}")  # título
    ax.set_xlabel("nº de ejemplos de entrenamiento")  # eje horizontal
    ax.set_ylabel("acierto")                    # eje vertical
    ax.legend(loc="lower right")                # leyenda abajo a la derecha

ax = ejes[2]                                    # tercer gráfico: curva de validación
ax.plot(profundidades, tr_v.mean(axis=1), "o-", label="entrenamiento")  # nota de entrenamiento por profundidad
ax.plot(profundidades, te_v.mean(axis=1), "o-", label="prueba")         # nota de prueba por profundidad
ax.axvline(mejor, color="gray", ls="--", label=f"mejor = {mejor}")      # línea vertical en la mejor profundidad
ax.set_title("Curva de validación · Árbol (max_depth)")  # título
ax.set_xlabel("max_depth (complejidad)")        # eje horizontal
ax.legend()                                     # leyenda
plt.tight_layout()                              # ajusta márgenes


# ==============================================================================
#  EXPLICACIÓN DEL GRÁFICO EN UN .TXT  (se crea y se abre al ejecutar)
# ==============================================================================
nb_n, nb_tr, nb_te = curvas["Naive Bayes (simple)"]  # datos finales de Naive Bayes
sv_n, sv_tr, sv_te = curvas["SVM (potente)"]    # datos finales de SVM
explicacion = f"""EXPLICACIÓN DEL GRÁFICO · 33 CURVAS DE APRENDIZAJE Y DE VALIDACIÓN
=================================================================

La ventana tiene TRES gráficos.

GRÁFICOS 1 y 2: CURVAS DE APRENDIZAJE (Naive Bayes y SVM)
- Responden a: "¿me ayudaría tener MÁS DATOS?"
- Eje horizontal: con cuántos ejemplos se ha entrenado el modelo (de pocos a todos).
- Eje vertical: el acierto (de 0,6 a 1).
- Línea AZUL ("apuntes"): la nota con los datos con los que entrenó.
- Línea NARANJA ("examen"): la nota con datos nuevos.
- La zona SOMBREADA entre las dos es la diferencia entre apuntes y examen.

- Naive Bayes (gráfico 1): las dos líneas se quedan relativamente BAJAS y se juntan pronto.
  Más datos ya casi no la mejoran: el modelo es demasiado simple (SUBAJUSTE).
  Con todos los datos: apuntes {nb_tr[-1]:.2f} | examen {nb_te[-1]:.2f}
- SVM (gráfico 2): los apuntes están casi en 1 y el examen va SUBIENDO al añadir datos,
  acercándose a los apuntes. Más datos sí le ayudan, y acaba muy alto.
  Con todos los datos: apuntes {sv_tr[-1]:.2f} | examen {sv_te[-1]:.2f}

GRÁFICO 3: CURVA DE VALIDACIÓN (árbol de decisión)
- Responde a: "¿mi modelo es demasiado simple o demasiado complicado?"
- Eje horizontal: max_depth = la profundidad del árbol (su complejidad), de 1 a 20.
- Eje vertical: el acierto.
- Línea AZUL: nota en entrenamiento.  Línea NARANJA: nota en prueba.
- Con poca profundidad (izquierda) las dos notas son bajas: SUBAJUSTE.
- Al aumentar la profundidad las dos suben; a partir de cierto punto la de entrenamiento
  sigue subiendo hasta casi 1, pero la de prueba se estanca: empieza el SOBREAJUSTE.
- La línea GRIS discontinua marca la mejor profundidad: {mejor} (nota en prueba {te_v.mean(axis=1).max():.2f}).

CÓMO LEER CUALQUIER CURVA
- Las dos BAJAS y juntas           -> modelo demasiado simple (más datos no ayudan).
- Apuntes ALTO y examen BAJO       -> sobreajuste (más datos o un modelo más simple).
- Las dos ALTAS y juntas           -> ¡modelo bueno!
"""                                             # texto con la explicación
ruta_txt = os.path.splitext(os.path.abspath(__file__))[0] + "_explicacion.txt"  # misma carpeta y nombre que este .py + _explicacion.txt
with open(ruta_txt, "w", encoding="utf-8") as archivo:  # crea el .txt
    archivo.write(explicacion)                  # escribe la explicación
print(f"\nExplicación del gráfico guardada en: {ruta_txt}")  # avisamos de dónde está
os.startfile(ruta_txt)                          # abre el .txt en el Bloc de notas (Windows)

plt.show()                                      # muestra el gráfico
