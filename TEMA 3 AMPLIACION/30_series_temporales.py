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
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor

# ★ ESPECÍFICO
from sklearn.model_selection import TimeSeriesSplit, cross_val_score


# ==============================================================================
#  PASO 2 · CONSEGUIR LOS DATOS (60 días de lecturas horarias)
# ==============================================================================
rng = np.random.default_rng(8)
fechas = pd.date_range("2026-01-01", periods=24 * 60, freq="h")
horas = fechas.hour.to_numpy()
dias = np.arange(len(fechas)) / 24
tendencia = 10 + 0.08 * dias                                  # poco a poco más calor
diaria = 4 * np.sin((horas - 9) / 24 * 2 * np.pi)             # día / noche
frente = np.convolve(rng.normal(0, 0.6, len(fechas)), np.ones(36) / 6, mode="same")  # borrascas
temp = tendencia + diaria + frente + rng.normal(0, 0.3, len(fechas))
df = pd.DataFrame({"temp": temp}, index=fechas)


# ==============================================================================
#  PASO 3 · PREPARAR: crear columnas a partir del tiempo   ★ ESPECÍFICO
# ==============================================================================
df["hora"] = df.index.hour
df["hora_sin"] = np.sin(df["hora"] / 24 * 2 * np.pi)   # la hora 23 y la 0 están "cerca"
df["hora_cos"] = np.cos(df["hora"] / 24 * 2 * np.pi)
for lag in [1, 2, 3, 24]:
    df[f"temp_hace_{lag}h"] = df["temp"].shift(lag)    # shift = mirar atrás
df["media_ult_6h"] = df["temp"].shift(1).rolling(6).mean()
df = df.dropna()       # las primeras filas no tienen pasado suficiente

columnas = ["hora_sin", "hora_cos", "temp_hace_1h", "temp_hace_2h", "temp_hace_3h",
            "temp_hace_24h", "media_ult_6h"]
X = df[columnas]
y = df["temp"]

# Separar por FECHA: los últimos 10 días son el "futuro"
corte = df.index[-24 * 10]
X_train, X_test = X[X.index < corte], X[X.index >= corte]
y_train, y_test = y[y.index < corte], y[y.index >= corte]
print(f"Entrenamos con {len(X_train)} horas (hasta {corte:%d/%m}) y probamos con las {len(X_test)} siguientes")


# ==============================================================================
#  PASO 4 · CREAR LOS MODELOS
# ==============================================================================
modelos = {
    "Ridge (lineal)": Ridge(alpha=1.0),
    "HistGradientBoosting": HistGradientBoostingRegressor(random_state=0),
}


# ==============================================================================
#  PASO 5, 6 y 7 · ENTRENAR, PREDECIR Y EVALUAR
# ==============================================================================
baseline = X_test["temp_hace_1h"]        # "hará lo mismo que hace una hora"
mae_base = mean_absolute_error(y_test, baseline)
print(f"\nPredicción tonta (igual que hace 1 h): se equivoca {mae_base:.3f} °C de media")

predicciones = {}
for nombre, m in modelos.items():
    m.fit(X_train, y_train)
    p = m.predict(X_test)
    predicciones[nombre] = p
    mae = mean_absolute_error(y_test, p)
    print(f"{nombre:<22}: se equivoca {mae:.3f} °C  ({(1 - mae / mae_base) * 100:+.0f} % vs tonta)")

tscv = TimeSeriesSplit(n_splits=5)
notas = -cross_val_score(Ridge(), X, y, cv=tscv, scoring="neg_mean_absolute_error")
print(f"\nTimeSeriesSplit (5 cortes, siempre pasado -> futuro): MAE {notas.round(3)}")

print("\nCoeficientes de Ridge (qué mira para predecir):")
for c, v in zip(columnas, modelos["Ridge (lineal)"].coef_):
    print(f"   {c:<15} {v:+.3f}")

print("\nOJO: aquí gana el modelo lineal. Los árboles (y el boosting) NO saben 'extrapolar':")
print("si en el futuro la temperatura sube a valores que nunca vieron, se quedan cortos.")


# ==============================================================================
#  PASO 8 · VISUALIZAR
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8))
ax1.plot(df.index, df["temp"], lw=0.8)
ax1.axvline(corte, color="red", ls="--", label="aquí empieza el 'futuro'")
ax1.set_title("60 días de temperatura")
ax1.legend()

ax2.plot(y_test.index, y_test, label="real", lw=2)
ax2.plot(y_test.index, baseline, label="tonta (hace 1 h)", alpha=0.6)
for nombre, p in predicciones.items():
    ax2.plot(y_test.index, p, label=nombre, alpha=0.8)
ax2.set_title("Últimos 10 días: real vs predicciones")
ax2.legend()

fig, ejes = plt.subplots(1, 1, figsize=(10, 3))
for i, (tr, te) in enumerate(tscv.split(X)):
    ejes.plot(tr, [i] * len(tr), color="tab:blue", lw=8)
    ejes.plot(te, [i] * len(te), color="tab:orange", lw=8)
ejes.set_title("TimeSeriesSplit: azul = entrena, naranja = prueba (siempre después)")
ejes.set_xlabel("posición en el tiempo")
ejes.set_ylabel("corte")
plt.tight_layout()
plt.show()
