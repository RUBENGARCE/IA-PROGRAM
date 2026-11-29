# ==============================================================================
#  EJEMPLO 26 · REGULARIZACIÓN: RIDGE Y LASSO
#  Familia: APRENDIZAJE SUPERVISADO -> REGRESIÓN
# ------------------------------------------------------------------------------
#  ¿QUÉ HACE?
#    Predice el consumo eléctrico de una casa con 30 columnas de datos,
#    pero solo 4 sirven de verdad; las otras 26 son ruido (columnas basura).
#    Con pocos datos, la regresión lineal normal se "lía" y da importancia
#    a la basura. Ridge y Lasso la frenan.
#
#  ¿CÓMO APRENDE?
#    Igual que la regresión lineal, pero añade una MULTA si los coeficientes
#    se hacen grandes:
#       error total = error de predicción + alpha × (tamaño de los coeficientes)
#    - RIDGE (L2): encoge todos los coeficientes, pero ninguno llega a 0.
#    - LASSO (L1): pone a 0 los que no sirven -> ¡elige columnas él solo!
#
#  IDEA PARA TONTITOS:
#    Un estudiante que se lo apunta TODO (incluso lo que el profe dice de
#    fútbol) se lía en el examen. La regularización es decirle:
#    "cada cosa que apuntes te cuesta un euro". Así solo apunta lo importante.
#
#  ★ LO ESPECIAL:
#    - alpha: cuánto se multa. 0 = regresión normal; muy grande = no aprende nada.
#    - Hay que ESCALAR (si no, la multa afecta distinto a cada columna).
#    - RidgeCV / LassoCV buscan el mejor alpha solos.
# ==============================================================================


# ==============================================================================
#  PASO 1 · IMPORTAR LIBRERÍAS
# ==============================================================================
import os                                       # para crear y abrir el .txt con la explicación del gráfico
import numpy as np                              # cálculos con números
import matplotlib.pyplot as plt                 # gráficos
from sklearn.model_selection import train_test_split  # separar entrenamiento y prueba
from sklearn.preprocessing import StandardScaler  # escalador
from sklearn.pipeline import make_pipeline      # unir escalado + modelo
from sklearn.metrics import r2_score            # nota R²

# ★ ESPECÍFICO DE ESTE MODELO
from sklearn.linear_model import LinearRegression, Ridge, Lasso, LassoCV  # regresión normal, Ridge, Lasso y Lasso con búsqueda de alpha


# ==============================================================================
#  PASO 2 · CONSEGUIR LOS DATOS
#  Solo 70 casas (35 para entrenar) y 30 columnas -> perfecto para sobreajustar.
# ==============================================================================
rng = np.random.default_rng(1)                  # generador aleatorio con semilla 1
n = 70                                          # número de casas
nombres = ["personas", "m2", "temp_exterior", "horas_en_casa"] + [f"basura_{i}" for i in range(1, 27)]  # 4 nombres útiles + basura_1 ... basura_26
X = rng.normal(0, 1, (n, 30))                   # tabla 70 x 30 con números al azar
consumo = 3 * X[:, 0] + 2 * X[:, 1] - 1.5 * X[:, 2] + 1 * X[:, 3] + rng.normal(0, 1.5, n)  # solo las 4 primeras columnas influyen, + ruido
y = consumo                                     # lo que queremos predecir


# ==============================================================================
#  PASO 3 · PREPARAR
# ==============================================================================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.5, random_state=1)  # mitad y mitad


# ==============================================================================
#  PASO 4 · CREAR LOS MODELOS         ★ ESPECÍFICO
#  Usamos Pipeline para que escalar + modelo vayan siempre juntos.
# ==============================================================================
modelos = {                                     # diccionario nombre -> modelo
    "Lineal normal": make_pipeline(StandardScaler(), LinearRegression()),  # sin multa
    "Ridge (alpha=5)": make_pipeline(StandardScaler(), Ridge(alpha=5)),    # multa L2
    "Lasso (alpha=0.3)": make_pipeline(StandardScaler(), Lasso(alpha=0.3)),  # multa L1
}                                               # fin del diccionario


# ==============================================================================
#  PASO 5 y 6 · ENTRENAR Y PREDECIR
#  PASO 7 · EVALUAR
# ==============================================================================
print(f"{'Modelo':<20} {'R² apuntes':>11} {'R² examen':>10} {'coef. a 0':>10}")  # cabecera de tabla
coeficientes = {}                               # guardamos los coeficientes de cada modelo
notas = {}                                      # guardamos las notas para el .txt
for nombre, modelo in modelos.items():          # recorremos cada modelo
    modelo.fit(X_train, y_train)                # entrenamos
    r2_train = r2_score(y_train, modelo.predict(X_train))  # nota con los datos de entrenamiento
    r2_test = r2_score(y_test, modelo.predict(X_test))     # nota con datos nuevos
    coef = modelo[-1].coef_                     # modelo[-1] = último paso del pipeline (el modelo); coef_ = sus coeficientes
    coeficientes[nombre] = coef                 # los guardamos
    notas[nombre] = (r2_train, r2_test)         # guardamos las notas
    print(f"{nombre:<20} {r2_train:11.2f} {r2_test:10.2f} {np.sum(np.abs(coef) < 1e-6):10d}")  # fila; 1e-6 = 0,000001 (cuenta los coeficientes prácticamente 0)

print("\nFíjate: la lineal normal saca mejor nota en los apuntes pero PEOR en el examen.")  # conclusión

lasso = modelos["Lasso (alpha=0.3)"][-1]        # el modelo Lasso ya entrenado
elegidas = [nombres[i] for i in np.flatnonzero(np.abs(lasso.coef_) > 1e-6)]  # flatnonzero = posiciones de los coeficientes no nulos
print(f"Columnas que Lasso considera útiles: {elegidas}")  # nombres de esas columnas

# ★ Buscar el mejor alpha automáticamente con validación cruzada
auto = make_pipeline(StandardScaler(), LassoCV(cv=5, random_state=0)).fit(X_train, y_train)  # prueba muchos alpha con validación cruzada
print(f"\nLassoCV elige alpha = {auto[-1].alpha_:.3f} -> R² examen = {r2_score(y_test, auto.predict(X_test)):.2f}")  # alpha elegido y su nota


# ==============================================================================
#  PASO 8 · VISUALIZAR
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17, 5))  # dos gráficos lado a lado

pos = np.arange(30)                             # posiciones 0..29 en el eje horizontal (una por columna)
ancho = 0.28                                    # ancho de cada barra
for i, (nombre, coef) in enumerate(coeficientes.items()):  # un grupo de barras por modelo
    ax1.bar(pos + (i - 1) * ancho, coef, ancho, label=nombre)  # desplazamos cada modelo un poco para que las barras no se tapen
ax1.set_xticks(pos)                             # una marca por columna
ax1.set_xticklabels(nombres, rotation=90)       # nombre de cada columna, girado 90°
ax1.axvline(3.5, color="gray", ls="--")         # línea vertical que separa las 4 útiles de la basura
ax1.set_title("Coeficientes: a la izquierda las 4 útiles, a la derecha basura")  # título
ax1.legend()                                    # leyenda

alphas = np.logspace(-3, 1, 60)                 # 60 valores de alpha de 0,001 a 10 (repartidos en escala logarítmica)
caminos = []                                    # coeficientes de Lasso para cada alpha
for a in alphas:                                # para cada alpha...
    m = make_pipeline(StandardScaler(), Lasso(alpha=a, max_iter=10000)).fit(X_train, y_train)  # ...entrenamos un Lasso
    caminos.append(m[-1].coef_)                 # ...y guardamos sus 30 coeficientes
caminos = np.array(caminos)                     # tabla 60 x 30
for j in range(30):                             # una línea por columna
    ax2.plot(alphas, caminos[:, j], color="C0" if j < 4 else "lightgray")  # azul si es útil, gris si es basura
ax2.set_xscale("log")                           # eje horizontal en escala logarítmica
ax2.set_xlabel("alpha (fuerza de la multa)")    # eje horizontal
ax2.set_ylabel("coeficiente")                   # eje vertical
ax2.set_title("Lasso: al subir alpha, la basura (gris) se va a 0 primero")  # título

plt.tight_layout()                              # ajusta márgenes


# ==============================================================================
#  EXPLICACIÓN DEL GRÁFICO EN UN .TXT  (se crea y se abre al ejecutar)
# ==============================================================================
explicacion = f"""EXPLICACIÓN DEL GRÁFICO · 26 REGULARIZACIÓN: RIDGE Y LASSO
==========================================================

La ventana tiene DOS gráficos.

GRÁFICO IZQUIERDO: LOS COEFICIENTES DE CADA MODELO
- Eje horizontal: las 30 columnas de datos. Las 4 primeras (personas, m2, temp_exterior,
  horas_en_casa) son las ÚTILES; las otras 26 (basura_1 ... basura_26) no influyen en nada.
  La línea gris discontinua separa las útiles de la basura.
- Eje vertical: el COEFICIENTE (peso) que cada modelo da a cada columna. Cuanto más alta
  (o más baja, si es negativa) la barra, más importancia le da.
- Hay 3 barras por columna, una por modelo (mira la leyenda para los colores).
- Lo que se ve:
    Lineal normal: da pesos bastante grandes también a columnas BASURA (se ha "liado").
    Ridge: encoge todos los pesos; la basura queda más pequeña, pero no llega a 0.
    Lasso: deja casi toda la basura EXACTAMENTE en 0 y conserva solo las útiles.

GRÁFICO DERECHO: CAMINO DE LASSO
- Eje horizontal: alpha (la fuerza de la multa), en escala logarítmica
  (cada marca vale 10 veces más que la anterior).
- Eje vertical: el valor de cada coeficiente.
- Cada LÍNEA es una columna: AZUL = columna útil, GRIS = columna basura.
- A la izquierda (multa casi nula) todos los coeficientes están "sueltos".
- Al ir a la derecha (más multa), las líneas grises caen a 0 enseguida; las azules
  aguantan mucho más. Con una multa enorme, al final todo acaba en 0.

RESULTADOS DE ESTA EJECUCIÓN (R² entrenamiento | R² examen)
""" + "".join(f"- {n:<20} {notas[n][0]:.2f} | {notas[n][1]:.2f}\n" for n in notas) + f"""- Columnas que Lasso considera útiles: {", ".join(elegidas)}
"""                                             # texto con la explicación (se une con la tabla de notas)
ruta_txt = os.path.splitext(os.path.abspath(__file__))[0] + "_explicacion.txt"  # misma carpeta y nombre que este .py + _explicacion.txt
with open(ruta_txt, "w", encoding="utf-8") as archivo:  # crea el .txt
    archivo.write(explicacion)                  # escribe la explicación
print(f"\nExplicación del gráfico guardada en: {ruta_txt}")  # avisamos de dónde está
os.startfile(ruta_txt)                          # abre el .txt en el Bloc de notas (Windows)

plt.show()                                      # muestra el gráfico
