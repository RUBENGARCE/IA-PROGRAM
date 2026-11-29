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
import os                                         # rutas de archivos y abrir el .txt
import numpy as np                                # cálculos con números
import pandas as pd                               # tablas de datos y lectura de CSV
import matplotlib.pyplot as plt                   # gráficos
from sklearn.ensemble import RandomForestRegressor  # bosque aleatorio para números
from sklearn.metrics import mean_absolute_error   # error medio

CARPETA = os.path.dirname(os.path.abspath(__file__))  # carpeta donde está este .py
ARCHIVO_CSV = os.path.join(CARPETA, "datos_sensor.csv")  # ruta completa del CSV
CREAR_DATOS_DE_EJEMPLO = True          # ★ pon False para usar tu propio CSV


# ==============================================================================
#  PASO 2 · CREAR EL CSV DE EJEMPLO (simula 30 días de un ESP01, 1 lectura/hora)
#  Incluye problemas típicos: huecos (wifi caído) y lecturas imposibles.
# ==============================================================================
if CREAR_DATOS_DE_EJEMPLO:                        # solo si queremos datos inventados
    np.random.seed(42)                            # semilla
    fechas = pd.date_range("2026-11-01", periods=30 * 24, freq="h")  # 720 fechas, una cada hora desde el 1 de noviembre
    hora = fechas.hour.values                     # hora del día de cada fecha (0-23)
    tendencia = np.linspace(0, -2, len(fechas))                     # se va enfriando el mes
    calefaccion = np.where((hora >= 7) & (hora < 23), 2.5, 0)       # encendida de día
    temp = (19 + tendencia + calefaccion          # temperatura base + enfriamiento + calefacción...
            + 1.5 * np.sin(2 * np.pi * (hora - 9) / 24)  # ...+ onda diaria (más calor por la tarde)...
            + np.random.normal(0, 0.3, len(fechas)))     # ...+ ruido del sensor
    hum = 55 - (temp - 19) * 2 + np.random.normal(0, 2, len(fechas))  # la humedad baja cuando sube la temperatura

    df_falso = pd.DataFrame({"fecha": fechas, "temperatura": temp.round(1), "humedad": hum.round(0)})  # tabla con las 3 columnas
    df_falso.loc[np.random.choice(len(df_falso), 20, replace=False), "temperatura"] = np.nan  # huecos: 20 filas al azar sin dato (NaN)
    df_falso.loc[[100, 300, 500], "temperatura"] = [-127.0, 85.0, -127.0]   # errores típicos del sensor
    df_falso.to_csv(ARCHIVO_CSV, index=False)     # guarda la tabla en el CSV (sin columna de número de fila)
    print(f"CSV de ejemplo creado: {ARCHIVO_CSV}")  # aviso


# ==============================================================================
#  PASO 3 · LEER EL CSV CON PANDAS
#  parse_dates convierte el texto "2026-11-01 00:00:00" en una fecha de verdad
# ==============================================================================
df = pd.read_csv(ARCHIVO_CSV, parse_dates=["fecha"])  # lee el CSV en una tabla (DataFrame)
print(f"\nLeídas {len(df)} filas. Primeras 5:")  # cuántas filas
print(df.head().to_string(index=False))           # las 5 primeras


# ==============================================================================
#  PASO 4 · LIMPIAR LOS DATOS              ★ ¡SIEMPRE HAY QUE HACERLO!
# ==============================================================================
print(f"\nHuecos vacíos (NaN): {df['temperatura'].isna().sum()}")  # isna = True donde no hay dato; sum los cuenta
imposibles = (df["temperatura"] < -20) | (df["temperatura"] > 50)  # "|" = O lógico: menor de -20 o mayor de 50
print(f"Lecturas imposibles (< -20° o > 50°): {imposibles.sum()}")  # cuántas hay

df.loc[imposibles, "temperatura"] = np.nan              # las imposibles pasan a ser huecos
df["temperatura"] = df["temperatura"].interpolate()     # rellena huecos con el valor intermedio
print("-> Lecturas imposibles eliminadas y huecos rellenados por interpolación")  # aviso


# ==============================================================================
#  PASO 5 · CREAR COLUMNAS NUEVAS (feature engineering)  ★ LA CLAVE DEL ÉXITO
#  El modelo solo sabe lo que le damos. Le damos pistas útiles:
# ==============================================================================
df["hora"] = df["fecha"].dt.hour                     # hora del día (0-23)
df["dia_semana"] = df["fecha"].dt.dayofweek          # 0 = lunes ... 6 = domingo
df["temp_ahora"] = df["temperatura"]                 # copia con un nombre más claro
df["temp_hace_1h"] = df["temperatura"].shift(1)      # shift = mover una fila hacia abajo
df["temp_hace_2h"] = df["temperatura"].shift(2)      # temperatura de hace 2 horas
df["temp_hace_24h"] = df["temperatura"].shift(24)    # misma hora de ayer

# Lo que queremos predecir: la temperatura de la SIGUIENTE hora
df["temp_proxima_hora"] = df["temperatura"].shift(-1)  # shift(-1) = mover una fila hacia arriba (el valor de la hora siguiente)

df = df.dropna()       # las primeras/últimas filas quedan incompletas por los shift
print(f"\nTabla preparada: {len(df)} filas. Columnas: {list(df.columns)}")  # resumen


# ==============================================================================
#  PASO 6 · SEPARAR POR TIEMPO              ★ ¡NO MEZCLAR AL AZAR!
#  Con datos de tiempo, se entrena con el PASADO y se prueba con el FUTURO.
#  Si mezclas, el modelo "ve el futuro" y la nota sale falsamente buena.
# ==============================================================================
entradas = ["hora", "dia_semana", "temp_ahora", "temp_hace_1h", "temp_hace_2h", "temp_hace_24h", "humedad"]  # columnas que usa el modelo
corte = df["fecha"].max() - pd.Timedelta(days=5)          # últimos 5 días para probar
train = df[df["fecha"] <= corte]                  # filas hasta el corte (pasado)
test = df[df["fecha"] > corte]                    # filas después del corte (futuro)
print(f"Entrenamos con {len(train)} horas y probamos con las últimas {len(test)} horas")  # resumen


# ==============================================================================
#  PASO 7 · ENTRENAR Y EVALUAR
#  Lo comparamos con una "predicción tonta": la próxima hora = igual que ahora.
#  Si el modelo no gana a la predicción tonta, ¡no sirve para nada!
# ==============================================================================
modelo = RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42)  # 200 árboles
modelo.fit(train[entradas], train["temp_proxima_hora"])  # entrena con el pasado
pred = modelo.predict(test[entradas])             # predice los últimos 5 días

error_modelo = mean_absolute_error(test["temp_proxima_hora"], pred)  # error medio del modelo
error_tonto = mean_absolute_error(test["temp_proxima_hora"], test["temp_ahora"])  # error de decir "igual que ahora"
print(f"\nPredicción tonta (igual que ahora): se equivoca {error_tonto:.2f}° de media")  # resultado
print(f"Random Forest:                      se equivoca {error_modelo:.2f}° de media")  # resultado
print(f"-> El modelo es un {(1 - error_modelo / error_tonto) * 100:.0f}% mejor que la predicción tonta")  # mejora en %

print("\n¿Qué pistas ha usado más?")              # título
for nombre, imp in sorted(zip(entradas, modelo.feature_importances_), key=lambda t: -t[1]):  # de más a menos importante
    print(f"   {nombre:14s} {'█' * int(imp * 40)} {imp * 100:.0f}%")  # barra de texto

# Predicción para "ahora mismo" (la última fila de los datos)
ultima = df[entradas].iloc[[-1]]                  # iloc[[-1]] = la última fila, como tabla
print(f"\nÚltima lectura: {df['fecha'].iloc[-1]:%d/%m %H:%M}, {ultima['temp_ahora'].iloc[0]:.1f}°")  # fecha y temperatura de la última lectura
print(f"Predicción para la siguiente hora: {modelo.predict(ultima)[0]:.1f}°")  # predicción


# ==============================================================================
#  PASO 8 · VISUALIZAR los últimos 5 días: real vs predicho
# ==============================================================================
plt.figure(figsize=(14, 5))                       # ventana ancha
plt.plot(test["fecha"], test["temp_proxima_hora"], color="royalblue", linewidth=2, label="Temperatura real")  # línea azul: lo que pasó
plt.plot(test["fecha"], pred, color="orangered", linestyle="--", linewidth=2, label="Predicción del modelo")  # línea roja discontinua: lo que predijo
plt.title(f"Predicción de la temperatura de la próxima hora (error medio {error_modelo:.2f}°)")  # título
plt.xlabel("Fecha")                               # eje horizontal
plt.ylabel("Temperatura (°C)")                    # eje vertical
plt.legend()                                      # leyenda
plt.grid(alpha=0.3)                               # cuadrícula
plt.tight_layout()                                # ajusta márgenes


# ==============================================================================
#  EXPLICACIÓN DEL GRÁFICO EN UN .TXT  (se crea y se abre al ejecutar)
# ==============================================================================
explicacion = f"""EXPLICACIÓN DEL GRÁFICO · 23 PROYECTO COMPLETO CON CSV DE SENSOR
================================================================

¿QUÉ SE VE?
- Eje horizontal: la fecha y hora de los ÚLTIMOS 5 DÍAS de datos (los que el modelo
  no usó para entrenar).
- Eje vertical: la temperatura de la habitación (°C).
- Línea AZUL continua: la temperatura REAL que midió el sensor una hora después.
- Línea ROJA discontinua: la temperatura que PREDIJO el modelo para esa hora, usando solo
  lo que sabía hasta el momento anterior.

¿CÓMO SE INTERPRETA?
- Se ven 5 "subidas y bajadas", una por día: la calefacción se enciende a las 7 h (la
  temperatura sube de golpe) y se apaga a las 23 h (baja).
- Cuanto más pegada va la línea roja a la azul, mejor predice el modelo.
- Donde más se separan suele ser en los CAMBIOS BRUSCOS (encendido y apagado de la
  calefacción): son lo más difícil de adivinar con una hora de antelación.
- Para saber si el modelo es útil lo comparamos con una "predicción tonta": decir que la
  temperatura de la próxima hora será igual que la de ahora.

RESULTADOS DE ESTA EJECUCIÓN
- Predicción tonta: se equivoca {error_tonto:.2f}° de media.
- Random Forest: se equivoca {error_modelo:.2f}° de media.
- El modelo es un {(1 - error_modelo / error_tonto) * 100:.0f} % mejor que la predicción tonta.
"""                                               # texto con la explicación
ruta_txt = os.path.splitext(os.path.abspath(__file__))[0] + "_explicacion.txt"  # misma carpeta y nombre que este .py + _explicacion.txt
with open(ruta_txt, "w", encoding="utf-8") as archivo:  # crea el .txt
    archivo.write(explicacion)                    # escribe la explicación
print(f"\nExplicación del gráfico guardada en: {ruta_txt}")  # avisamos de dónde está
os.startfile(ruta_txt)                            # abre el .txt en el Bloc de notas (Windows)

plt.show()                                        # muestra el gráfico
