# ==============================================================================
#  EJEMPLO 30 · SERIES TEMPORALES (predecir el futuro con el pasado)
#  Familia: APRENDIZAJE SUPERVISADO -> REGRESIÓN con datos en el tiempo
# ------------------------------------------------------------------------------
#  ¿QUÉ HACE?
#    Predice la temperatura de la PRÓXIMA hora usando las lecturas de las
#    horas anteriores, como haría el sensor de un ESP01 (ejemplo 23).
#
#  ¿CÓMO APRENDE?
#    Convertimos el tiempo en columnas ("lags" o retrasos):
#       temp_hace_1h, temp_hace_2h, temp_hace_24h, hora_del_día …  ->  temp_ahora
#    Y después usamos un modelo normal de regresión.
#
#  IDEA PARA TONTITOS:
#    Para adivinar qué tiempo hará en una hora, lo más útil es mirar qué
#    tiempo hace AHORA y qué tiempo hizo AYER a esta misma hora.
#
#  ★ LO ESPECIAL (¡MUY IMPORTANTE!):
#    - NUNCA se mezclan los datos al azar: se entrena con el pasado y se
#      prueba con el futuro. Si no, el modelo "hace trampa" mirando el futuro.
#    - TimeSeriesSplit: validación cruzada que respeta el orden del tiempo.
#    - Siempre hay que compararse con una predicción tonta (baseline):
#      "dentro de una hora hará la misma temperatura que ahora".
# ==============================================================================


# ==============================================================================
#  PASO 1 · IMPORTAR LIBRERÍAS
# ==============================================================================
import os                                       # para crear y abrir el .txt con la explicación del gráfico
import numpy as np                              # cálculos con números
import pandas as pd                             # tablas de datos con fechas
import matplotlib.pyplot as plt                 # gráficos
from sklearn.metrics import mean_absolute_error # error medio
from sklearn.linear_model import Ridge          # regresión lineal con regularización
from sklearn.ensemble import HistGradientBoostingRegressor  # boosting por histogramas

# ★ ESPECÍFICO
from sklearn.model_selection import TimeSeriesSplit, cross_val_score  # validación cruzada que respeta el tiempo


# ==============================================================================
#  PASO 2 · CONSEGUIR LOS DATOS (60 días de lecturas horarias)
# ==============================================================================
rng = np.random.default_rng(8)                  # generador aleatorio con semilla 8
fechas = pd.date_range("2026-01-01", periods=24 * 60, freq="h")  # 1440 fechas, una por hora
horas = fechas.hour.to_numpy()                  # hora del día de cada lectura
dias = np.arange(len(fechas)) / 24              # días transcurridos (con decimales)
tendencia = 10 + 0.08 * dias                                  # poco a poco más calor
diaria = 4 * np.sin((horas - 9) / 24 * 2 * np.pi)             # día / noche
frente = np.convolve(rng.normal(0, 0.6, len(fechas)), np.ones(36) / 6, mode="same")  # borrascas (ruido suavizado que dura varias horas)
temp = tendencia + diaria + frente + rng.normal(0, 0.3, len(fechas))  # temperatura final = suma de todo + ruido del sensor
df = pd.DataFrame({"temp": temp}, index=fechas) # tabla con la temperatura y las fechas como índice


# ==============================================================================
#  PASO 3 · PREPARAR: crear columnas a partir del tiempo   ★ ESPECÍFICO
# ==============================================================================
df["hora"] = df.index.hour                      # hora del día
df["hora_sin"] = np.sin(df["hora"] / 24 * 2 * np.pi)   # la hora 23 y la 0 están "cerca"
df["hora_cos"] = np.cos(df["hora"] / 24 * 2 * np.pi)   # seno + coseno = la hora como un punto en un reloj
for lag in [1, 2, 3, 24]:                       # retrasos de 1, 2, 3 y 24 horas
    df[f"temp_hace_{lag}h"] = df["temp"].shift(lag)    # shift = mirar atrás
df["media_ult_6h"] = df["temp"].shift(1).rolling(6).mean()  # media de las 6 horas anteriores
df = df.dropna()       # las primeras filas no tienen pasado suficiente

columnas = ["hora_sin", "hora_cos", "temp_hace_1h", "temp_hace_2h", "temp_hace_3h",
            "temp_hace_24h", "media_ult_6h"]   # columnas que usará el modelo
X = df[columnas]                                # entradas
y = df["temp"]                                  # lo que queremos predecir

# Separar por FECHA: los últimos 10 días son el "futuro"
corte = df.index[-24 * 10]                      # fecha en la que empiezan los últimos 10 días
X_train, X_test = X[X.index < corte], X[X.index >= corte]  # antes del corte = entrenamiento; después = prueba
y_train, y_test = y[y.index < corte], y[y.index >= corte]  # lo mismo para y
print(f"Entrenamos con {len(X_train)} horas (hasta {corte:%d/%m}) y probamos con las {len(X_test)} siguientes")  # resumen


# ==============================================================================
#  PASO 4 · CREAR LOS MODELOS
# ==============================================================================
modelos = {                                     # diccionario nombre -> modelo
    "Ridge (lineal)": Ridge(alpha=1.0),         # modelo lineal
    "HistGradientBoosting": HistGradientBoostingRegressor(random_state=0),  # modelo de árboles
}                                               # fin


# ==============================================================================
#  PASO 5, 6 y 7 · ENTRENAR, PREDECIR Y EVALUAR
# ==============================================================================
baseline = X_test["temp_hace_1h"]        # "hará lo mismo que hace una hora"
mae_base = mean_absolute_error(y_test, baseline)  # error de la predicción tonta
print(f"\nPredicción tonta (igual que hace 1 h): se equivoca {mae_base:.3f} °C de media")  # resultado

predicciones = {}                               # predicciones de cada modelo
errores_modelos = {}                            # error medio de cada modelo (para el .txt)
for nombre, m in modelos.items():               # recorremos los modelos
    m.fit(X_train, y_train)                     # entrenamos con el pasado
    p = m.predict(X_test)                       # predecimos el futuro
    predicciones[nombre] = p                    # guardamos
    mae = mean_absolute_error(y_test, p)        # error medio
    errores_modelos[nombre] = mae               # guardamos
    print(f"{nombre:<22}: se equivoca {mae:.3f} °C  ({(1 - mae / mae_base) * 100:+.0f} % vs tonta)")  # resultado

tscv = TimeSeriesSplit(n_splits=5)              # 5 cortes que siempre entrenan con el pasado y prueban con el futuro
notas = -cross_val_score(Ridge(), X, y, cv=tscv, scoring="neg_mean_absolute_error")  # el signo "-" convierte el error negativo en positivo
print(f"\nTimeSeriesSplit (5 cortes, siempre pasado -> futuro): MAE {notas.round(3)}")  # error en cada corte

print("\nCoeficientes de Ridge (qué mira para predecir):")  # título
for c, v in zip(columnas, modelos["Ridge (lineal)"].coef_):  # cada columna con su peso
    print(f"   {c:<15} {v:+.3f}")                # nombre y peso con signo

print("\nOJO: aquí gana el modelo lineal. Los árboles (y el boosting) NO saben 'extrapolar':")  # aviso
print("si en el futuro la temperatura sube a valores que nunca vieron, se quedan cortos.")    # explicación


# ==============================================================================
#  PASO 8 · VISUALIZAR
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8))  # primera ventana: dos gráficos uno encima del otro
ax1.plot(df.index, df["temp"], lw=0.8)          # los 60 días de temperatura (lw = grosor de línea)
ax1.axvline(corte, color="red", ls="--", label="aquí empieza el 'futuro'")  # línea vertical roja en el corte
ax1.set_title("60 días de temperatura")         # título
ax1.legend()                                    # leyenda

ax2.plot(y_test.index, y_test, label="real", lw=2)  # temperatura real de los últimos 10 días
ax2.plot(y_test.index, baseline, label="tonta (hace 1 h)", alpha=0.6)  # predicción tonta
for nombre, p in predicciones.items():          # cada modelo...
    ax2.plot(y_test.index, p, label=nombre, alpha=0.8)  # ...con su predicción
ax2.set_title("Últimos 10 días: real vs predicciones")  # título
ax2.legend()                                    # leyenda

fig, ejes = plt.subplots(1, 1, figsize=(10, 3)) # segunda ventana: esquema de TimeSeriesSplit
for i, (tr, te) in enumerate(tscv.split(X)):    # para cada uno de los 5 cortes (tr = posiciones de entrenamiento, te = de prueba)
    ejes.plot(tr, [i] * len(tr), color="tab:blue", lw=8)   # barra azul: tramo de entrenamiento
    ejes.plot(te, [i] * len(te), color="tab:orange", lw=8) # barra naranja: tramo de prueba
ejes.set_title("TimeSeriesSplit: azul = entrena, naranja = prueba (siempre después)")  # título
ejes.set_xlabel("posición en el tiempo")        # eje horizontal
ejes.set_ylabel("corte")                        # eje vertical
plt.tight_layout()                              # ajusta márgenes


# ==============================================================================
#  EXPLICACIÓN DEL GRÁFICO EN UN .TXT  (se crea y se abre al ejecutar)
# ==============================================================================
tabla = "".join(f"- {n:<22} se equivoca {e:.3f} °C de media\n" for n, e in errores_modelos.items())  # una línea por modelo
explicacion = f"""EXPLICACIÓN DE LOS GRÁFICOS · 30 SERIES TEMPORALES
=================================================

Este programa abre DOS ventanas a la vez.

VENTANA 1, GRÁFICO DE ARRIBA: "60 días de temperatura"
- Eje horizontal: la fecha (60 días desde el 1 de enero).
- Eje vertical: la temperatura (°C).
- La línea sube y baja cada día (más calor por la tarde, más frío de madrugada), tiene
  "ondulaciones" de varios días (borrascas) y en conjunto va SUBIENDO poco a poco (tendencia).
- La línea ROJA discontinua marca dónde empieza el "futuro": los últimos 10 días, que el
  modelo NO ve al entrenar. Todo lo de la izquierda es el pasado con el que aprende.

VENTANA 1, GRÁFICO DE ABAJO: "Últimos 10 días: real vs predicciones"
- Es un "zoom" a la parte derecha de la línea roja.
- Línea "real" (gruesa): lo que pasó de verdad.
- Línea "tonta (hace 1 h)": predecir que hará lo mismo que hace una hora. Va siempre una
  hora "retrasada" respecto a la real.
- Líneas de "Ridge (lineal)" y "HistGradientBoosting": las predicciones de los dos modelos.
- La que más se pega a la línea real es la mejor. Fíjate en que el boosting (árboles) se
  queda algo corto en los picos más altos: nunca vio temperaturas tan altas al entrenar y
  los árboles no saben "extrapolar" más allá de lo que han visto.

VENTANA 2: "TimeSeriesSplit"
- Esquema de la validación cruzada para series temporales. Cada FILA es uno de los 5 cortes.
- Eje horizontal: la posición en el tiempo (de la primera a la última hora).
- AZUL = tramo con el que se entrena.  NARANJA = tramo con el que se prueba.
- El tramo naranja SIEMPRE va DESPUÉS del azul: nunca se entrena con el futuro. Y en cada
  corte el tramo azul crece (se usa cada vez más pasado).

RESULTADOS DE ESTA EJECUCIÓN
- Predicción tonta: se equivoca {mae_base:.3f} °C de media
{tabla}"""                                      # texto con la explicación
ruta_txt = os.path.splitext(os.path.abspath(__file__))[0] + "_explicacion.txt"  # misma carpeta y nombre que este .py + _explicacion.txt
with open(ruta_txt, "w", encoding="utf-8") as archivo:  # crea el .txt
    archivo.write(explicacion)                  # escribe la explicación
print(f"\nExplicación de los gráficos guardada en: {ruta_txt}")  # avisamos de dónde está
os.startfile(ruta_txt)                          # abre el .txt en el Bloc de notas (Windows)

plt.show()                                      # muestra las dos ventanas de gráficos
