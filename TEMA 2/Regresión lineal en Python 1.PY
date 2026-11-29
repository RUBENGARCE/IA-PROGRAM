# =============================================================================
# REGRESIÓN LINEAL SIMPLE CON SCIKIT-LEARN: CÓDIGO EXPLICADO LÍNEA POR LÍNEA
# Cada bloque lleva: QUÉ HACE / POR QUÉ ESTÁ ASÍ / ALTERNATIVAS Y VALORES POSIBLES
# El código es el mismo que enviaste; solo se han añadido comentarios.
# =============================================================================

# -----------------------------------------------------------------------------
# 1. BACKEND DE MATPLOTLIB
# -----------------------------------------------------------------------------
import matplotlib
# QUÉ HACE: importa el paquete base de matplotlib (no pyplot todavía).
# POR QUÉ: hay que elegir el "backend" (el motor que dibuja) ANTES de importar pyplot.

matplotlib.use('TkAgg')  # Debe ir antes de importar pyplot
# QUÉ HACE: le dice a matplotlib que dibuje las ventanas con Tkinter (interfaz gráfica de Python).
# POR QUÉ: es el backend con ventana que suele venir incluido con Python en Windows/Linux.
# REQUISITO: que esté instalado tkinter (en Linux: sudo apt install python3-tk).
# ALTERNATIVAS:
#   'Agg'      -> no abre ventana; solo genera imágenes (plt.savefig). Ideal en servidores,
#                 Docker, CI o scripts sin pantalla. Si TkAgg te da error, prueba esto.
#   'QtAgg'    -> ventana con Qt (necesita PyQt5/PyQt6/PySide). Más moderna y con más botones.
#   'MacOSX'   -> backend nativo en macOS.
#   'WebAgg'   -> abre los gráficos en el navegador.
#   En Jupyter/Colab no hace falta usarlo: se usa "%matplotlib inline" o "%matplotlib widget".
#   Si lo quitas, matplotlib elige un backend por defecto según tu sistema.

# -----------------------------------------------------------------------------
# 2. IMPORTACIONES
# -----------------------------------------------------------------------------
import os
# QUÉ HACE: importa el módulo "os" (sistema operativo) de la librería estándar de Python.
# POR QUÉ: lo usamos para crear el .txt con la explicación de los gráficos y abrirlo.

import numpy as np
# QUÉ HACE: importa NumPy (cálculo con arrays). "np" es el alias estándar.

import matplotlib.pyplot as plt
# QUÉ HACE: importa la interfaz de dibujo de matplotlib. "plt" es el alias estándar.

import joblib  # Para guardar y cargar el modelo
# QUÉ HACE: librería para guardar objetos Python en disco, optimizada para arrays de NumPy.
# ALTERNATIVAS: pickle (estándar de Python), skops (más seguro para modelos de sklearn),
#               ONNX (formato portable entre lenguajes y sistemas).

from sklearn.linear_model import LinearRegression
# QUÉ HACE: importa el modelo de regresión lineal por mínimos cuadrados ordinarios.

from sklearn.model_selection import train_test_split
# QUÉ HACE: importa la función que reparte los datos en entrenamiento y prueba.

from sklearn.metrics import mean_squared_error, r2_score
# QUÉ HACE: importa dos métricas para medir la calidad del modelo (MSE y R²).
# OTRAS MÉTRICAS: mean_absolute_error (MAE), root_mean_squared_error (RMSE, sklearn >= 1.4),
#                 median_absolute_error, mean_absolute_percentage_error (MAPE).

# -----------------------------------------------------------------------------
# 3. GENERACIÓN DE DATOS SIMULADOS
# -----------------------------------------------------------------------------
# Generar datos simulados
np.random.seed(42)
# QUÉ HACE: fija la semilla del generador aleatorio.
# POR QUÉ: así los números "aleatorios" son los mismos en cada ejecución y los resultados
#          son reproducibles. El 42 es solo una convención (puede ser cualquier entero).
# ALTERNATIVAS: quita la línea para obtener datos distintos cada vez; o usa la API moderna:
#   rng = np.random.default_rng(42); X = 2 * rng.random((100, 1))
#   (recomendada por NumPy en código nuevo; np.random.seed es la API "legacy").

X = 2 * np.random.rand(100, 1)           # Variable independiente (0 a 2)
# QUÉ HACE: crea 100 números aleatorios uniformes en [0, 1) y los multiplica por 2 -> [0, 2).
# POR QUÉ (100, 1): scikit-learn exige que X sea una matriz 2D de forma
#   (n_muestras, n_características). Aquí hay 100 muestras y 1 característica.
# CONFIGURABLE: el 100 (nº de muestras: más muestras = estimación más estable),
#   el factor 2 (rango de X), y (100, 3) si quisieras 3 variables independientes.
# ALTERNATIVAS: np.random.randn (normal), np.linspace(0, 2, 100).reshape(-1, 1) (puntos
#   equiespaciados, sin azar).

y = 4 + 3 * X + np.random.randn(100, 1)  # Variable dependiente + ruido
# QUÉ HACE: define la relación real y = 4 + 3·X y le suma ruido normal (media 0, desviación 1).
# POR QUÉ: así sabemos la "verdad": intercepto real = 4 y pendiente real = 3.
#   Al entrenar, el modelo debería recuperar valores cercanos a 4 y 3.
# CONFIGURABLE: 4 (intercepto real), 3 (pendiente real), y la escala del ruido:
#   0.5 * np.random.randn(...) -> menos ruido, R² más alto;
#   3 * np.random.randn(...)   -> más ruido, R² más bajo.
# FORMA (100, 1): y también es 2D. Muchos ejemplos usan y.ravel() (1D); ambas formas valen
#   en LinearRegression, pero cambia la forma de coef_ e intercept_ (ver más abajo).

# -----------------------------------------------------------------------------
# 4. DIVISIÓN ENTRENAMIENTO / PRUEBA
# -----------------------------------------------------------------------------
# Dividir los datos en entrenamiento (80%) y prueba (20%)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
# QUÉ HACE: baraja los datos y los separa: 80 muestras para entrenar y 20 para evaluar.
# POR QUÉ: evaluar con datos que el modelo NO ha visto da una idea honesta de cómo
#   generalizará. Si evaluaras con los mismos datos de entrenamiento, el resultado sería
#   demasiado optimista.
# PARÁMETROS:
#   test_size=0.2     -> 20% para prueba. Valores habituales: 0.1 a 0.3. Con pocos datos,
#                        usa validación cruzada en vez de un único corte. También acepta
#                        un entero (nº de muestras). Alternativa: train_size.
#   random_state=42   -> hace el reparto reproducible. Cambiarlo cambia qué muestras caen
#                        en cada conjunto (y por tanto un poco las métricas).
#   shuffle=True      -> (por defecto) baraja antes de dividir. Usa shuffle=False con series
#                        temporales (no se deben mezclar en el tiempo).
#   stratify=...      -> mantiene proporciones de clases, pero solo tiene sentido en
#                        clasificación, no en regresión.
# FUTURO: si ajustas hiperparámetros, añade un tercer conjunto de validación o usa
#   cross_val_score / GridSearchCV para no "contaminar" el conjunto de prueba.

# -----------------------------------------------------------------------------
# 5. CREAR Y ENTRENAR EL MODELO
# -----------------------------------------------------------------------------
# Crear y entrenar el modelo de Regresión Lineal
model = LinearRegression()
# QUÉ HACE: crea el modelo (todavía sin entrenar) con sus valores por defecto.
# PARÁMETROS CONFIGURABLES:
#   fit_intercept=True  -> (por defecto) calcula el intercepto. Pon False solo si tus datos
#                          ya pasan por el origen (0,0).
#   copy_X=True         -> copia X para no modificar tus datos originales.
#   n_jobs=None         -> nº de procesos en paralelo (solo útil con varias salidas en y).
#   positive=False      -> con True obliga a que los coeficientes sean >= 0.
# (El parámetro antiguo "normalize" ya no existe: escala los datos con StandardScaler.)
# ALTERNATIVAS: Ridge (regulariza con L2), Lasso (L1, puede poner coeficientes a 0),
#   ElasticNet (mezcla), SGDRegressor (para datos enormes), PolynomialFeatures + LinearRegression
#   (relaciones curvas), RandomForestRegressor / GradientBoosting (relaciones no lineales).

model.fit(X_train, y_train)
# QUÉ HACE: entrena el modelo. Calcula la recta que minimiza la suma de errores al cuadrado
#   usando SOLO los datos de entrenamiento.
# POR QUÉ solo entrenamiento: para que la prueba sea realmente "datos nuevos".

# -----------------------------------------------------------------------------
# 6. PREDICCIÓN SOBRE LOS DATOS DE PRUEBA
# -----------------------------------------------------------------------------
# Predicciones en el conjunto de prueba
y_pred = model.predict(X_test)
# QUÉ HACE: aplica la recta aprendida (y = intercepto + coeficiente·X) a X_test.
# RESULTADO: array de forma (20, 1) con las predicciones.
# FUTURO: para predecir un valor nuevo, pásalo también como matriz 2D:
#   model.predict([[1.5]])  -> predicción para X = 1.5

# -----------------------------------------------------------------------------
# 7. PARÁMETROS APRENDIDOS
# -----------------------------------------------------------------------------
# Imprimir los parámetros del modelo
print("Intercepto:", model.intercept_)
# QUÉ HACE: muestra el término independiente aprendido (debería rondar 4).
# FORMA: array de 1 elemento, p. ej. [4.14]. Si y fuera 1D, sería un número suelto.

print("Coeficiente:", model.coef_)
# QUÉ HACE: muestra la pendiente aprendida (debería rondar 3).
# FORMA: array [[2.9...]] (1 salida x 1 característica). Con varias características habría
#   un coeficiente por cada una, en el mismo orden que las columnas de X.
# INTERPRETACIÓN: por cada unidad que aumenta X, y aumenta de media "coeficiente" unidades.

# -----------------------------------------------------------------------------
# 8. PRIMER GRÁFICO: DATOS Y RECTA
# -----------------------------------------------------------------------------
# Visualizar los resultados
plt.scatter(X, y, color="blue", label="Datos originales")
# QUÉ HACE: dibuja la nube de puntos. Usa TODOS los datos (entrenamiento y prueba).
# CONFIGURABLE: color ("blue", "#1f77b4"), s=tamaño del punto, alpha=transparencia (0 a 1),
#   marker ("o", "x", "^"), label=texto de la leyenda.
# ALTERNATIVA: dibujar train y test con colores distintos para ver el reparto.

plt.plot(X, model.predict(X), color="red", linewidth=2, label="Línea de regresión")
# QUÉ HACE: dibuja la recta del modelo evaluándolo sobre todos los X.
# DETALLE IMPORTANTE: X no está ordenado, y plt.plot une los puntos en el orden que recibe.
#   Aquí no se nota porque todos los puntos están sobre la misma recta, pero con modelos
#   no lineales saldría una línea en zigzag. Forma más limpia:
#     xs = np.linspace(X.min(), X.max(), 100).reshape(-1, 1)
#     plt.plot(xs, model.predict(xs), ...)
# CONFIGURABLE: linewidth (grosor), linestyle ("-", "--", ":"), color.

plt.xlabel("X (Variable independiente)")
# QUÉ HACE: etiqueta del eje horizontal. Mejor con nombre y unidades en datos reales.

plt.ylabel("y (Variable dependiente)")
# QUÉ HACE: etiqueta del eje vertical.

plt.title("Regresión Lineal")
# QUÉ HACE: título del gráfico. Configurable con fontsize=14, etc.

plt.legend()
# QUÉ HACE: muestra la leyenda con los "label" definidos antes.
# CONFIGURABLE: loc="upper left" / "best" (por defecto), fontsize, ncol.

# -----------------------------------------------------------------------------
# 8b. EXPLICACIÓN DE LOS GRÁFICOS EN UN .TXT (se crea y se abre al ejecutar)
#     Va antes del primer plt.show() porque show() pausa el programa.
# -----------------------------------------------------------------------------
explicacion = f"""EXPLICACIÓN DE LOS GRÁFICOS · REGRESIÓN LINEAL SIMPLE
=====================================================

Este programa abre DOS ventanas de gráfico, una detrás de otra
(la segunda aparece cuando cierras la primera).

PRIMER GRÁFICO: "Regresión Lineal"
- Eje horizontal (X): la variable independiente (lo que conocemos), de 0 a 2.
- Eje vertical (y): la variable dependiente (lo que queremos predecir).
- Puntos AZULES: los 100 datos (entrenamiento + prueba).
- Línea ROJA: la recta que ha aprendido el modelo.
- Los puntos se reparten por encima y por debajo de la recta por el "ruido" que se añadió
  a los datos. La recta pasa por el centro de la nube: es la que menos se equivoca de media.
- La regla real con la que se inventaron los datos es y = 4 + 3·X.
  El modelo ha aprendido: y = {model.intercept_[0]:.2f} + {model.coef_[0][0]:.2f}·X (muy parecida).

SEGUNDO GRÁFICO: "Comparativa: Real vs Predicción"
- Mismos ejes que el primero, pero solo con los 20 datos de PRUEBA (que el modelo no vio).
- Puntos AZULES: el valor REAL de cada dato de prueba.
- Puntos ROJOS: el valor que PREDICE el modelo para ese mismo X. Todos caen sobre la recta.
- Línea VERDE: la recta del modelo.
- La distancia VERTICAL entre un punto azul y el rojo que tiene justo encima o debajo es el
  ERROR (residuo) de esa predicción. Cuanto más cortas sean esas distancias, mejor.
- En la consola verás el MSE (error cuadrático medio, cuanto más bajo mejor) y el R²
  (de 0 a 1, cuanto más cerca de 1 mejor).
"""
# QUÉ HACE: guarda en "explicacion" el texto del .txt. Con f""" ... """ lo que va entre
#   {llaves} se sustituye por su valor (aquí, el intercepto y la pendiente aprendidos).

ruta_txt = os.path.splitext(os.path.abspath(__file__))[0] + "_explicacion.txt"
# QUÉ HACE: ruta del .txt: misma carpeta y nombre que este programa + "_explicacion.txt".

with open(ruta_txt, "w", encoding="utf-8") as archivo:
    archivo.write(explicacion)
# QUÉ HACE: crea (o sobrescribe) el .txt y escribe el texto, con tildes bien guardadas.

print(f"\nExplicación de los gráficos guardada en: {ruta_txt}")
# QUÉ HACE: avisa por pantalla de dónde está el .txt.

os.startfile(ruta_txt)
# QUÉ HACE: abre el .txt con el programa predeterminado de Windows (Bloc de notas).

plt.show()
# QUÉ HACE: abre la ventana con el gráfico y PAUSA el script hasta que la cierres.
# ALTERNATIVAS: plt.savefig("grafico.png", dpi=150) antes de show() (o en vez de él con el
#   backend 'Agg'); plt.show(block=False) para no bloquear; plt.close() para liberar memoria.

# -----------------------------------------------------------------------------
# 9. GUARDAR EL MODELO ENTRENADO
# -----------------------------------------------------------------------------
# Guardar el modelo entrenado
joblib.dump(model, "modelo_regresion.pkl")
# QUÉ HACE: serializa el modelo entrenado y lo guarda en el fichero modelo_regresion.pkl.
# POR QUÉ: así puedes reutilizarlo sin volver a entrenar.
# CONFIGURABLE: la ruta ("modelos/v1.joblib"; la extensión .joblib es más habitual),
#   compress=3 (comprime el fichero; 0 a 9).
# SEGURIDAD: nunca cargues un .pkl/.joblib de una fuente que no sea de confianza, porque
#   puede ejecutar código al cargarse. Alternativas más seguras: skops, ONNX.
# BUENA PRÁCTICA: guarda también la versión de scikit-learn con la que lo entrenaste;
#   cargar el modelo con otra versión puede fallar o dar resultados distintos.

print("Modelo guardado como 'modelo_regresion.pkl'.")
# QUÉ HACE: mensaje informativo. Si usas rutas, imprímela con una f-string.

# -----------------------------------------------------------------------------
# 10. CARGAR EL MODELO
# -----------------------------------------------------------------------------
# Cargar el modelo entrenado
loaded_model = joblib.load("modelo_regresion.pkl")
# QUÉ HACE: lee el fichero y reconstruye el modelo ya entrenado, con los mismos
#   coeficientes. No hace falta volver a llamar a fit().
# POR QUÉ aquí: demuestra el ciclo guardar -> cargar. En un proyecto real, normalmente
#   se guarda en un script de entrenamiento y se carga en otro (la aplicación que predice).

print("Modelo cargado con éxito.")
# QUÉ HACE: mensaje informativo. En código real conviene envolver la carga en try/except
#   (FileNotFoundError, etc.).

# Predicción usando el modelo cargado
y_pred = loaded_model.predict(X_test)
# QUÉ HACE: repite la predicción con el modelo cargado. Sobrescribe la variable y_pred
#   anterior. Los valores son idénticos, lo que confirma que se guardó bien.
# COMPROBACIÓN OPCIONAL: np.allclose(model.predict(X_test), y_pred) debería dar True.

# -----------------------------------------------------------------------------
# 11. COMPARAR REALES Y PREDICHOS
# -----------------------------------------------------------------------------
# Comparativa entre valores reales y predichos (primeros 5)
for real, predicho in zip(y_test[:5], y_pred[:5]):
    # QUÉ HACE: recorre en paralelo los 5 primeros valores reales y predichos.
    # zip empareja elementos; los cortes [:5] limitan a 5. Cámbialo a [:10], etc.
    # Cada "real" y "predicho" es un array de 1 elemento (porque y es 2D).
    print(f"Real: {real[0]:.2f}, Predicho: {predicho[0]:.2f}")
    # QUÉ HACE: imprime cada pareja. real[0] extrae el número del array.
    # ".2f" = 2 decimales. Configurable: ".3f", ".1f"...
    # FUTURO: con y 1D (y.ravel()) usarías "real" directamente, sin [0].

# -----------------------------------------------------------------------------
# 12. EVALUACIÓN
# -----------------------------------------------------------------------------
# Evaluar el modelo
mse = mean_squared_error(y_test, y_pred)  # Error cuadrático medio
# QUÉ HACE: media de (real - predicho)². Penaliza mucho los errores grandes.
# UNIDADES: las de y al cuadrado. Como el ruido real tiene desviación 1, un MSE cercano
#   a 1 es lo esperable (el ruido es irreducible).
# ALTERNATIVAS: RMSE = raíz del MSE (misma unidad que y):
#   from sklearn.metrics import root_mean_squared_error  (sklearn >= 1.4)
#   o bien np.sqrt(mse). MAE (error absoluto medio) es más robusto a valores atípicos.

r2 = r2_score(y_test, y_pred)             # Coeficiente R²
# QUÉ HACE: proporción de la variabilidad de y que explica el modelo.
# INTERPRETACIÓN: 1 = perfecto; 0 = no mejora a predecir siempre la media; puede ser
#   negativo (peor que la media). Aquí, con ruido moderado, suele salir alto (≈0.7-0.8).
# FUTURO: con varias variables usa R² ajustado; para una estimación más fiable,
#   cross_val_score(model, X, y, cv=5, scoring="r2").

print(f"\nError cuadrático medio (MSE): {mse:.2f}")
# QUÉ HACE: imprime el MSE con 2 decimales. "\n" deja una línea en blanco antes.

print(f"Coeficiente R^2: {r2:.2f}")
# QUÉ HACE: imprime el R² con 2 decimales.

# -----------------------------------------------------------------------------
# 13. SEGUNDO GRÁFICO: REALES VS. PREDICHOS
# -----------------------------------------------------------------------------
# Visualización comparativa: reales vs predichos
plt.scatter(X_test, y_test, color="blue", label="Valores reales")
# QUÉ HACE: dibuja solo los 20 puntos de prueba con su valor real (azul).
# NOTA: como la figura anterior se cerró con plt.show(), esta empieza en blanco.
#   Si no hubiera show() entre medias, se superpondrían; para controlarlo usa
#   plt.figure() o fig, ax = plt.subplots() (estilo orientado a objetos, recomendado).

plt.scatter(X_test, y_pred, color="red", label="Valores predichos")
# QUÉ HACE: dibuja lo que el modelo predice para esos mismos X (rojo). Quedan todos
#   alineados sobre la recta. La distancia vertical entre un punto azul y su rojo
#   es el error (residuo) de esa muestra.

plt.plot(X, model.predict(X), color="green", linewidth=2, label="Línea de regresión")
# QUÉ HACE: dibuja la recta del modelo (verde). Mismo detalle que antes sobre ordenar X.

plt.xlabel("X (Variable independiente)")
plt.ylabel("y (Variable dependiente)")
plt.title("Comparativa: Real vs Predicción")
# QUÉ HACEN: etiquetas de ejes y título, como en el primer gráfico.

plt.legend()
# QUÉ HACE: leyenda con los tres elementos.

plt.show()
# QUÉ HACE: abre la ventana y espera a que se cierre.

# -----------------------------------------------------------------------------
# IDEAS PARA EVOLUCIONAR ESTE SCRIPT
# -----------------------------------------------------------------------------
# 1. Pipeline: Pipeline([("scaler", StandardScaler()), ("modelo", LinearRegression())])
#    -> guarda un solo objeto con preprocesado y modelo, y evita fugas de datos.
# 2. Validación cruzada: cross_val_score(model, X, y, cv=5) para métricas más estables.
# 3. Gráfico de residuos: plt.scatter(y_pred, y_test - y_pred) para ver si hay patrones
#    (señal de que la relación no es lineal).
# 4. Datos reales: sustituye la simulación por pandas.read_csv(...) y selecciona columnas.
# 5. Varias variables: X con más columnas; el coeficiente tendrá un valor por cada una.
# 6. Modelos más flexibles si el R² es bajo: PolynomialFeatures, Ridge/Lasso, bosques.
# 7. Orientado a objetos en matplotlib: fig, ax = plt.subplots(); ax.scatter(...), ax.plot(...).