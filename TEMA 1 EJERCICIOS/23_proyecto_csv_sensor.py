# ==============================================================================
#  EJEMPLO 23 · PROYECTO COMPLETO CON UN CSV DE SENSOR (tipo ESP01)
#  Tema práctico: DE UN ARCHIVO DE DATOS REAL A UN MODELO QUE PREDICE
# ------------------------------------------------------------------------------
#  ¿QUÉ HACE?
#    Predice la TEMPERATURA DE LA PRÓXIMA HORA en una habitación a partir de
#    lo que el sensor ha medido hasta ahora.
#
#  LOS PASOS DE UN PROYECTO REAL:
#    1. Crear/conseguir el CSV        (aquí lo inventamos, como si fuera del ESP01)
#    2. Leerlo con pandas
#    3. LIMPIARLO                    (huecos vacíos, lecturas imposibles)
#    4. Crear COLUMNAS NUEVAS útiles  (hora del día, temperatura de hace 1 h...)
#    5. Separar por TIEMPO           (entrenar con el pasado, probar con el futuro)
#    6. Entrenar y comparar con una "predicción tonta"
#    7. Visualizar
#
#  ★ PARA USAR TUS DATOS REALES:
#    Pon CREAR_DATOS_DE_EJEMPLO = False y cambia ARCHIVO_CSV por tu archivo.
#    Tu CSV debe tener columnas: fecha, temperatura, humedad
# ==============================================================================


# ==============================================================================
#  PASO 1 · IMPORTAR LIBRERÍAS Y CONFIGURACIÓN
# ==============================================================================
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

CARPETA = os.path.dirname(os.path.abspath(__file__))
ARCHIVO_CSV = os.path.join(CARPETA, "datos_sensor.csv")
CREAR_DATOS_DE_EJEMPLO = True          # ★ pon False para usar tu propio CSV


# ==============================================================================
#  PASO 2 · CREAR EL CSV DE EJEMPLO (simula 30 días de un ESP01, 1 lectura/hora)
#  Incluye problemas típicos: huecos (wifi caído) y lecturas imposibles.
# ==============================================================================
if CREAR_DATOS_DE_EJEMPLO:
    np.random.seed(42)
    fechas = pd.date_range("2026-11-01", periods=30 * 24, freq="h")
    hora = fechas.hour.values
    tendencia = np.linspace(0, -2, len(fechas))                     # se va enfriando el mes
    calefaccion = np.where((hora >= 7) & (hora < 23), 2.5, 0)       # encendida de día
    temp = (19 + tendencia + calefaccion
            + 1.5 * np.sin(2 * np.pi * (hora - 9) / 24)
            + np.random.normal(0, 0.3, len(fechas)))
    hum = 55 - (temp - 19) * 2 + np.random.normal(0, 2, len(fechas))

    df_falso = pd.DataFrame({"fecha": fechas, "temperatura": temp.round(1), "humedad": hum.round(0)})
    df_falso.loc[np.random.choice(len(df_falso), 20, replace=False), "temperatura"] = np.nan  # huecos
    df_falso.loc[[100, 300, 500], "temperatura"] = [-127.0, 85.0, -127.0]   # errores típicos del sensor
    df_falso.to_csv(ARCHIVO_CSV, index=False)
    print(f"CSV de ejemplo creado: {ARCHIVO_CSV}")


# ==============================================================================
#  PASO 3 · LEER EL CSV CON PANDAS
#  parse_dates convierte el texto "2026-11-01 00:00:00" en una fecha de verdad
# ==============================================================================
df = pd.read_csv(ARCHIVO_CSV, parse_dates=["fecha"])
print(f"\nLeídas {len(df)} filas. Primeras 5:")
print(df.head().to_string(index=False))


# ==============================================================================
#  PASO 4 · LIMPIAR LOS DATOS              ★ ¡SIEMPRE HAY QUE HACERLO!
# ==============================================================================
print(f"\nHuecos vacíos (NaN): {df['temperatura'].isna().sum()}")
imposibles = (df["temperatura"] < -20) | (df["temperatura"] > 50)
print(f"Lecturas imposibles (< -20° o > 50°): {imposibles.sum()}")

df.loc[imposibles, "temperatura"] = np.nan              # las imposibles pasan a ser huecos
df["temperatura"] = df["temperatura"].interpolate()     # rellena huecos con el valor intermedio
print("-> Lecturas imposibles eliminadas y huecos rellenados por interpolación")


# ==============================================================================
#  PASO 5 · CREAR COLUMNAS NUEVAS (feature engineering)  ★ LA CLAVE DEL ÉXITO
#  El modelo solo sabe lo que le damos. Le damos pistas útiles:
# ==============================================================================
df["hora"] = df["fecha"].dt.hour                     # hora del día (0-23)
df["dia_semana"] = df["fecha"].dt.dayofweek          # 0 = lunes ... 6 = domingo
df["temp_ahora"] = df["temperatura"]
df["temp_hace_1h"] = df["temperatura"].shift(1)      # shift = mover una fila hacia abajo
df["temp_hace_2h"] = df["temperatura"].shift(2)
df["temp_hace_24h"] = df["temperatura"].shift(24)    # misma hora de ayer

# Lo que queremos predecir: la temperatura de la SIGUIENTE hora
df["temp_proxima_hora"] = df["temperatura"].shift(-1)

df = df.dropna()       # las primeras/últimas filas quedan incompletas por los shift
print(f"\nTabla preparada: {len(df)} filas. Columnas: {list(df.columns)}")


# ==============================================================================
#  PASO 6 · SEPARAR POR TIEMPO              ★ ¡NO MEZCLAR AL AZAR!
#  Con datos de tiempo, se entrena con el PASADO y se prueba con el FUTURO.
#  Si mezclas, el modelo "ve el futuro" y la nota sale falsamente buena.
# ==============================================================================
entradas = ["hora", "dia_semana", "temp_ahora", "temp_hace_1h", "temp_hace_2h", "temp_hace_24h", "humedad"]
corte = df["fecha"].max() - pd.Timedelta(days=5)          # últimos 5 días para probar
train = df[df["fecha"] <= corte]
test = df[df["fecha"] > corte]
print(f"Entrenamos con {len(train)} horas y probamos con las últimas {len(test)} horas")


# ==============================================================================
#  PASO 7 · ENTRENAR Y EVALUAR
#  Lo comparamos con una "predicción tonta": la próxima hora = igual que ahora.
#  Si el modelo no gana a la predicción tonta, ¡no sirve para nada!
# ==============================================================================
modelo = RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42)
modelo.fit(train[entradas], train["temp_proxima_hora"])
pred = modelo.predict(test[entradas])

error_modelo = mean_absolute_error(test["temp_proxima_hora"], pred)
error_tonto = mean_absolute_error(test["temp_proxima_hora"], test["temp_ahora"])
print(f"\nPredicción tonta (igual que ahora): se equivoca {error_tonto:.2f}° de media")
print(f"Random Forest:                      se equivoca {error_modelo:.2f}° de media")
print(f"-> El modelo es un {(1 - error_modelo / error_tonto) * 100:.0f}% mejor que la predicción tonta")

print("\n¿Qué pistas ha usado más?")
for nombre, imp in sorted(zip(entradas, modelo.feature_importances_), key=lambda t: -t[1]):
    print(f"   {nombre:14s} {'█' * int(imp * 40)} {imp * 100:.0f}%")

# Predicción para "ahora mismo" (la última fila de los datos)
ultima = df[entradas].iloc[[-1]]
print(f"\nÚltima lectura: {df['fecha'].iloc[-1]:%d/%m %H:%M}, {ultima['temp_ahora'].iloc[0]:.1f}°")
print(f"Predicción para la siguiente hora: {modelo.predict(ultima)[0]:.1f}°")


# ==============================================================================
#  PASO 8 · VISUALIZAR los últimos 5 días: real vs predicho
# ==============================================================================
plt.figure(figsize=(14, 5))
plt.plot(test["fecha"], test["temp_proxima_hora"], color="royalblue", linewidth=2, label="Temperatura real")
plt.plot(test["fecha"], pred, color="orangered", linestyle="--", linewidth=2, label="Predicción del modelo")
plt.title(f"Predicción de la temperatura de la próxima hora (error medio {error_modelo:.2f}°)")
plt.xlabel("Fecha")
plt.ylabel("Temperatura (°C)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
