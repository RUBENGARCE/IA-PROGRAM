# =============================================================================
# REGRESIÓN LINEAL MÚLTIPLE (PRECIO DE VIVIENDAS): CÓDIGO EXPLICADO LÍNEA POR LÍNEA
# Cada bloque lleva: QUÉ HACE / POR QUÉ ESTÁ ASÍ / ALTERNATIVAS Y VALORES POSIBLES
# Instalación en Windows (PowerShell): pip install numpy pandas matplotlib scikit-learn
# =============================================================================

# -----------------------------------------------------------------------------
# 1. IMPORTACIONES
# -----------------------------------------------------------------------------
import os
# QUÉ HACE: importa el módulo "os" (sistema operativo) de la librería estándar de Python.
# POR QUÉ: lo usamos al final para crear el .txt con la explicación del gráfico y abrirlo.

import numpy as np
# QUÉ HACE: importa NumPy (cálculo con arrays y números aleatorios). "np" es el alias estándar.

import pandas as pd
# QUÉ HACE: importa pandas (tablas de datos llamadas DataFrame). "pd" es el alias estándar.
# POR QUÉ: con datos reales, normalmente vienen de un CSV o Excel y pandas los carga fácil.

import matplotlib.pyplot as plt
# QUÉ HACE: importa la interfaz de dibujo de matplotlib.
# NOTA: aquí no se fuerza ningún backend (a diferencia del ejemplo anterior con TkAgg).
#   Matplotlib elige uno por defecto, así que funciona sin configurar nada en la mayoría de equipos.

from sklearn.linear_model import LinearRegression
# QUÉ HACE: importa el modelo de regresión lineal (mínimos cuadrados ordinarios).
# ALTERNATIVAS: Ridge, Lasso, ElasticNet (regularizadas, útiles con muchas variables
#   o variables muy correlacionadas), SGDRegressor (datos enormes).

from sklearn.model_selection import train_test_split, cross_val_score
# QUÉ HACE: train_test_split reparte datos en entrenamiento/prueba; cross_val_score hace
#   validación cruzada (varios repartos distintos para una medida más fiable).

from sklearn.pipeline import Pipeline
# QUÉ HACE: encadena pasos (preprocesado + modelo) en un solo objeto.
# POR QUÉ: evita errores (como escalar con datos de prueba por accidente) y permite guardar
#   todo junto con joblib.

from sklearn.preprocessing import StandardScaler
# QUÉ HACE: importa el escalador que deja cada variable con media 0 y desviación 1.
# ALTERNATIVAS: MinMaxScaler (deja valores entre 0 y 1), RobustScaler (resistente a atípicos).

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
# QUÉ HACE: importa las métricas para medir el error del modelo.

# -----------------------------------------------------------------------------
# 2. DATOS SIMULADOS
# -----------------------------------------------------------------------------
# 1. Datos simulados (sustituye esto por pd.read_csv("tus_datos.csv") con datos reales)
rng = np.random.default_rng(7)  # generador moderno de NumPy, reproducible
# QUÉ HACE: crea un generador de números aleatorios con semilla 7.
# POR QUÉ: la semilla hace que salgan siempre los mismos datos (resultados reproducibles).
#   Si la cambias (por ejemplo 123), obtendrás otros datos y métricas ligeramente distintas.
# DIFERENCIA con el ejemplo anterior: default_rng es la API moderna que recomienda NumPy;
#   np.random.seed + np.random.rand es la API antigua ("legacy").

n = 300
# QUÉ HACE: número de viviendas simuladas.
# CONFIGURABLE: más filas = modelo más estable (con 30, las métricas saltarían mucho).

datos = pd.DataFrame({
    # QUÉ HACE: crea una tabla con 4 columnas, una por variable independiente.
    "metros":        rng.uniform(40, 200, n),        # superficie en m²
    # uniform(40, 200, n): n números decimales repartidos por igual entre 40 y 200.
    # ALTERNATIVA: rng.normal(100, 30, n) para que se concentren alrededor de 100 m².
    "habitaciones":  rng.integers(1, 6, n),          # 1 a 5
    # integers(1, 6, n): enteros de 1 a 5 (el límite superior, 6, NO se incluye).
    "antiguedad":    rng.integers(0, 60, n),         # años
    # enteros de 0 a 59 años.
    "km_al_centro":  rng.uniform(0.5, 20, n),        # distancia al centro
    # decimales entre 0,5 y 20 km.
})

# Relación "real" que el modelo tendrá que descubrir (más ruido)
datos["precio"] = (
    # QUÉ HACE: crea la columna a predecir (variable dependiente) a partir de las demás.
    30_000
    # intercepto real: precio base si todo fuera 0. (El "_" en 30_000 es solo para leer mejor.)
    + 2_200 * datos["metros"]
    # cada m² suma 2.200 €  (coeficiente real = 2200)
    + 8_000 * datos["habitaciones"]
    # cada habitación suma 8.000 €
    - 900   * datos["antiguedad"]
    # cada año de antigüedad resta 900 €
    - 4_500 * datos["km_al_centro"]
    # cada km de distancia al centro resta 4.500 €
    + rng.normal(0, 15_000, n)                        # ruido: lo que no explican las variables
    # ruido aleatorio normal: media 0, desviación 15.000 €.
    # CONFIGURABLE: subir 15_000 baja el R²; bajarlo lo acerca a 1. En la vida real el ruido
    #   representa todo lo que no tienes en cuenta (reforma, orientación, barrio...).
)
# POR QUÉ así: como conocemos los coeficientes reales (2200, 8000, -900, -4500), podemos
#   comprobar si el modelo los recupera.

print("Primeras filas:")
# QUÉ HACE: imprime un título.
print(datos.head(), "\n")
# QUÉ HACE: muestra las 5 primeras filas de la tabla. head(10) mostraría 10.
# "\n" deja una línea en blanco después.
# ÚTIL en datos reales: también datos.info(), datos.describe(), datos.isna().sum().

# -----------------------------------------------------------------------------
# 3. SEPARAR X (VARIABLES INDEPENDIENTES) E y (LO QUE SE PREDICE)
# -----------------------------------------------------------------------------
X = datos[["metros", "habitaciones", "antiguedad", "km_al_centro"]]  # DataFrame 2D
# QUÉ HACE: selecciona las 4 columnas de entrada. Los dobles corchetes devuelven una tabla 2D,
#   que es lo que scikit-learn exige para X (filas = muestras, columnas = variables).
# CONFIGURABLE: añade o quita columnas para probar qué variables ayudan al modelo.
# ALTERNATIVA: datos.drop(columns="precio") (todas las columnas menos el precio).

y = datos["precio"]                                                   # Serie 1D
# QUÉ HACE: selecciona la columna objetivo. Con corchetes simples es una serie 1D.
# DIFERENCIA con el ejemplo anterior: allí y era 2D (100, 1). Aquí es 1D, la forma más habitual.
#   Con y 1D, intercept_ es un número y coef_ es un vector simple.

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
# QUÉ HACE: separa 240 filas para entrenar (80%) y 60 para probar (20%).
# PARÁMETROS:
#   test_size=0.2     -> fracción para prueba (habitual: 0.1 a 0.3).
#   random_state=42   -> reparto reproducible.
#   shuffle=True      -> baraja antes de dividir (por defecto). Con series temporales
#                        (precios por fecha) usa shuffle=False.

# -----------------------------------------------------------------------------
# 4. PIPELINE: ESCALAR Y DESPUÉS REGRESIÓN LINEAL
# -----------------------------------------------------------------------------
# StandardScaler deja cada variable con media 0 y desviación 1.
# En regresión lineal simple no cambia las predicciones, pero hace que los coeficientes
# sean comparables entre sí (sirve para ver qué variable pesa más).
modelo = Pipeline([
    # QUÉ HACE: define una lista de pasos (nombre, objeto). Se ejecutan en orden.
    ("escalado", StandardScaler()),
    # Paso 1: aprende la media y la desviación de X_train y transforma los datos.
    # Importante: al predecir, aplica las MISMAS medias/desviaciones de entrenamiento.
    ("regresion", LinearRegression()),
    # Paso 2: el modelo lineal, que recibe los datos ya escalados.
    # Los nombres ("escalado", "regresion") son libres; sirven para acceder luego a cada paso.
])
# CONFIGURABLE: añade pasos (PolynomialFeatures para curvas, SimpleImputer para rellenar huecos)
#   o cambia el último paso por Ridge(alpha=1.0), Lasso(alpha=0.1), etc.

modelo.fit(X_train, y_train)
# QUÉ HACE: entrena toda la cadena: ajusta el escalador y luego la regresión con los datos
#   de entrenamiento. Nunca se ve X_test aquí.

# -----------------------------------------------------------------------------
# 5. QUÉ HA APRENDIDO EL MODELO
# -----------------------------------------------------------------------------
reg = modelo.named_steps["regresion"]
# QUÉ HACE: saca del pipeline el paso "regresion" (el LinearRegression ya entrenado) para
#   poder leer sus coeficientes.

coef = pd.Series(reg.coef_, index=X.columns).sort_values(key=abs, ascending=False)
# QUÉ HACE: convierte los coeficientes en una serie con el nombre de cada variable y la
#   ordena por valor absoluto (de más a menos influyente).
# POR QUÉ key=abs: así -24.921 (km al centro) cuenta como grande aunque sea negativo.
# OJO: son coeficientes sobre datos ESCALADOS: miden el efecto de subir 1 desviación estándar
#   en cada variable. Por eso no son 2200, 8000, etc. Para obtener los valores "en euros por
#   m²" divide por la desviación de cada variable (o entrena sin StandardScaler).

print("Intercepto (precio medio):", round(reg.intercept_, 2))
# QUÉ HACE: imprime el intercepto. Con datos escalados equivale al precio medio de las
#   viviendas de entrenamiento (la vivienda "media" en todas las variables).

print("Coeficientes (por cada desviación estándar de cada variable):")
print(coef.round(2), "\n")
# QUÉ HACE: imprime los coeficientes con 2 decimales. Positivo = sube el precio;
#   negativo = lo baja. El mayor en valor absoluto es la variable que más pesa (metros).

# -----------------------------------------------------------------------------
# 6. EVALUACIÓN EN DATOS DE PRUEBA
# -----------------------------------------------------------------------------
y_pred = modelo.predict(X_test)
# QUÉ HACE: predice el precio de las 60 viviendas de prueba (el pipeline escala X_test solo).

mse = mean_squared_error(y_test, y_pred)
# QUÉ HACE: error cuadrático medio. Penaliza más los errores grandes. Está en €².

print(f"MAE  (error medio absoluto): {mean_absolute_error(y_test, y_pred):,.0f} €")
# QUÉ HACE: media de |real - predicho|. Es el error "típico" en euros, fácil de interpretar.
# ":,.0f" = separador de miles y 0 decimales.
# CUÁNDO USARLO: es más robusto que MSE cuando hay valores atípicos.

print(f"RMSE (raíz del error cuadrático): {np.sqrt(mse):,.0f} €")
# QUÉ HACE: raíz del MSE: vuelve a euros. Penaliza más los errores grandes que el MAE.
# ALTERNATIVA (sklearn >= 1.4): root_mean_squared_error(y_test, y_pred).
# Aquí se acerca a 15.000 € porque ese es el ruido que metimos en los datos.

print(f"R²: {r2_score(y_test, y_pred):.3f}")
# QUÉ HACE: proporción de variación del precio que explica el modelo (1 = perfecto,
#   0 = no mejora a predecir siempre la media). ":.3f" = 3 decimales.

# Validación cruzada: repite el entrenamiento con 5 particiones distintas.
# Da una idea más fiable que un único reparto train/test.
r2_cv = cross_val_score(modelo, X, y, cv=5, scoring="r2")
# QUÉ HACE: divide los datos en 5 trozos; entrena con 4 y prueba con 1, repitiendo 5 veces.
#   Devuelve 5 valores de R² (uno por trozo).
# PARÁMETROS:
#   cv=5                       -> nº de particiones (5 o 10 son lo habitual).
#   scoring="r2"               -> métrica. Otras: "neg_mean_absolute_error",
#                                 "neg_root_mean_squared_error" (negativas por convención:
#                                 sklearn siempre intenta MAXIMIZAR).
# NOTA: usa X e y completos porque la validación cruzada hace sus propios repartos.

print(f"R² en validación cruzada (5 particiones): {r2_cv.mean():.3f} ± {r2_cv.std():.3f}\n")
# QUÉ HACE: imprime la media y la desviación de los 5 R². Una desviación pequeña significa
#   que el modelo es estable con distintos repartos de datos.

# -----------------------------------------------------------------------------
# 7. PREDECIR UNA VIVIENDA NUEVA
# -----------------------------------------------------------------------------
nueva = pd.DataFrame([{"metros": 90, "habitaciones": 3, "antiguedad": 10, "km_al_centro": 5}])
# QUÉ HACE: crea una tabla con una sola vivienda nueva. Debe tener las MISMAS columnas, con
#   los mismos nombres, que X. Cámbialos para probar otros casos.

print(f"Precio estimado de la vivienda nueva: {modelo.predict(nueva)[0]:,.0f} €")
# QUÉ HACE: predice con el pipeline (que escala solo) y [0] extrae el único resultado.
# FUTURO: pasa varias filas a la vez para obtener varias predicciones.

# -----------------------------------------------------------------------------
# 8. GRÁFICOS: REAL VS PREDICHO Y RESIDUOS
# -----------------------------------------------------------------------------
fig, ejes = plt.subplots(1, 2, figsize=(12, 5))
# QUÉ HACE: crea una figura con 1 fila y 2 columnas de gráficos. "ejes" es un array con los
#   dos gráficos (ejes[0] el izquierdo, ejes[1] el derecho).
# PARÁMETROS: figsize=(ancho, alto) en pulgadas. subplots(2, 2) daría 4 gráficos.
# POR QUÉ este estilo: es el estilo orientado a objetos de matplotlib, más ordenado
#   que usar plt.scatter, plt.title... directamente.

# Real vs predicho: si el modelo fuera perfecto, todos los puntos estarían sobre la diagonal
ejes[0].scatter(y_test, y_pred, alpha=0.7)
# QUÉ HACE: dibuja un punto por vivienda: X = precio real, Y = precio predicho.
# alpha=0.7 hace los puntos algo transparentes (0 invisible, 1 opaco).

lim = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
# QUÉ HACE: calcula el mínimo y el máximo de ambos conjuntos para trazar la diagonal
#   cubriendo todo el rango.

ejes[0].plot(lim, lim, color="red", linestyle="--", label="Predicción perfecta")
# QUÉ HACE: dibuja la diagonal y = x. Cuanto más cerca de ella estén los puntos, mejor.
# linestyle: "--" discontinua; "-" continua; ":" punteada.

ejes[0].set_xlabel("Precio real (€)")
ejes[0].set_ylabel("Precio predicho (€)")
ejes[0].set_title("Real vs predicho")
# QUÉ HACEN: etiquetas de los ejes y título del gráfico izquierdo (en estilo orientado a
#   objetos se usa set_xlabel, set_ylabel y set_title, no plt.xlabel...).

ejes[0].legend()
# QUÉ HACE: muestra la leyenda con el label de la diagonal.

# Residuos: error de cada predicción. Deben quedar repartidos al azar alrededor de 0;
# si ves una curva o un abanico, la relación no es del todo lineal.
residuos = y_test - y_pred
# QUÉ HACE: residuo = real - predicho. Positivo: el modelo se quedó corto; negativo: se pasó.

ejes[1].scatter(y_pred, residuos, alpha=0.7)
# QUÉ HACE: dibuja cada residuo frente al precio predicho.

ejes[1].axhline(0, color="red", linestyle="--")
# QUÉ HACE: dibuja una línea horizontal en 0 como referencia (error nulo).

ejes[1].set_xlabel("Precio predicho (€)")
ejes[1].set_ylabel("Residuo (real - predicho)")
ejes[1].set_title("Residuos")
# QUÉ HACEN: etiquetas y título del gráfico derecho.
# QUÉ MIRAR: si ves una forma de "U" o de embudo, el modelo lineal se queda corto.
#   Prueba entonces PolynomialFeatures, transformar y con np.log, o modelos de árboles.

plt.tight_layout()
# QUÉ HACE: ajusta los márgenes para que no se pisen títulos y etiquetas.

plt.savefig("regresion_viviendas.png", dpi=120)  # guarda la imagen además de mostrarla
# QUÉ HACE: guarda la figura en un fichero PNG en la carpeta actual.
# PARÁMETROS: dpi=120 (resolución; 150-300 para informes); también acepta .pdf o .svg.
# IMPORTANTE: va ANTES de plt.show(), porque tras cerrar la ventana la figura se descarta.

# -----------------------------------------------------------------------------
# 9. EXPLICACIÓN DEL GRÁFICO EN UN .TXT (se crea y se abre al ejecutar)
# -----------------------------------------------------------------------------
explicacion = f"""EXPLICACIÓN DEL GRÁFICO · REGRESIÓN LINEAL MÚLTIPLE (VIVIENDAS)
==============================================================

La ventana tiene DOS gráficos.

GRÁFICO IZQUIERDO: REAL VS PREDICHO
- Eje horizontal: el precio REAL de cada vivienda de prueba (€).
- Eje vertical: el precio que PREDIJO el modelo (€).
- Cada PUNTO es una vivienda.
- LÍNEA ROJA discontinua (diagonal): la predicción perfecta (predicho = real).
    Punto ENCIMA de la diagonal -> el modelo la ha valorado de MÁS.
    Punto DEBAJO de la diagonal -> el modelo la ha valorado de MENOS.
- Si los puntos forman una nube estrecha pegada a la diagonal, el modelo acierta mucho.

GRÁFICO DERECHO: RESIDUOS
- Eje horizontal: el precio predicho (€).
- Eje vertical: el RESIDUO = real - predicho, es decir, el error de cada vivienda.
- LÍNEA ROJA horizontal en 0: error nulo.
- Lo que hay que buscar: puntos repartidos AL AZAR por encima y por debajo del 0, sin
  ninguna forma. Eso significa que la relación es lineal y el modelo es adecuado.
- Si vieras una CURVA o un ABANICO (los errores crecen hacia un lado), el modelo lineal
  se estaría quedando corto.

RESULTADOS DE ESTA EJECUCIÓN
- Error medio (MAE): {mean_absolute_error(y_test, y_pred):,.0f} €
- R² en prueba: {r2_score(y_test, y_pred):.3f}
- R² en validación cruzada: {r2_cv.mean():.3f} ± {r2_cv.std():.3f}
- Variable que más pesa: {coef.index[0]}
"""
# QUÉ HACE: guarda en la variable "explicacion" el texto que irá en el .txt.
# f""" ... """ = texto de varias líneas en el que lo que va entre {llaves} se sustituye
#   por su valor (así el .txt incluye los resultados reales de esta ejecución).

ruta_txt = os.path.splitext(os.path.abspath(__file__))[0] + "_explicacion.txt"
# QUÉ HACE: construye la ruta del .txt: misma carpeta y mismo nombre que este .py,
#   cambiando ".py" por "_explicacion.txt".
# __file__ = ruta de este programa; abspath la hace completa; splitext separa la extensión.

with open(ruta_txt, "w", encoding="utf-8") as archivo:
    archivo.write(explicacion)
# QUÉ HACE: abre (o crea) el .txt en modo escritura ("w" = sobrescribe si ya existía) y
#   escribe el texto. encoding="utf-8" para que las tildes y la "ñ" se guarden bien.
#   "with" cierra el archivo automáticamente al terminar el bloque.

print(f"\nExplicación del gráfico guardada en: {ruta_txt}")
# QUÉ HACE: avisa por pantalla de dónde se ha guardado el .txt.

os.startfile(ruta_txt)
# QUÉ HACE: abre el .txt con el programa predeterminado de Windows (normalmente el Bloc
#   de notas). Solo existe en Windows; en Mac/Linux habría que usar otro método.

plt.show()
# QUÉ HACE: abre la ventana y pausa el script hasta que la cierres.
# ALTERNATIVA: plt.show(block=False) para que no bloquee; plt.close(fig) para liberar memoria.

# -----------------------------------------------------------------------------
# IDEAS PARA EVOLUCIONAR ESTE PROGRAMA
# -----------------------------------------------------------------------------
# 1. Datos reales: pd.read_csv("viviendas.csv") y limpiar valores vacíos (SimpleImputer).
# 2. Variables de texto (barrio, tipo): OneHotEncoder dentro de un ColumnTransformer.
# 3. Regularización: sustituir LinearRegression por Ridge o Lasso y elegir alpha con GridSearchCV.
# 4. Relaciones curvas: añadir PolynomialFeatures(degree=2) al pipeline.
# 5. Guardar el pipeline completo: joblib.dump(modelo, "modelo_viviendas.joblib").
# 6. Interpretar mejor: entrenar sin StandardScaler para que los coeficientes salgan en €/m².
