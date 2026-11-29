# ==============================================================================
#  EJEMPLO 5 · DETECCIÓN DE ANOMALÍAS CON ISOLATION FOREST
#  Familia: APRENDIZAJE NO SUPERVISADO -> ENCONTRAR COSAS RARAS
# ------------------------------------------------------------------------------
#  ¿QUÉ HACE?
#    Encuentra datos que NO SE PARECEN al resto.
#    Aquí: un sensor de temperatura (¡como el de tu ESP01!) mide cada hora
#    durante 10 días. A veces falla o pasa algo raro (una ventana abierta,
#    un fuego, el sensor se estropea...). Queremos detectarlo SOLO.
#
#  ¿CÓMO APRENDE?
#    Va partiendo los datos con cortes al azar. Un dato RARO queda aislado
#    con muy pocos cortes (está solo, lejos de todos). Un dato NORMAL
#    necesita muchos cortes porque está rodeado de otros parecidos.
#
#  IDEA PARA TONTITOS:
#    Juego de "¿Quién es quién?": si con 1 o 2 preguntas ya lo encuentras,
#    es porque es muy raro.
#
#  ★ DIFERENCIA CON LOS DEMÁS:
#    - Responde  1 = NORMAL   y   -1 = ANOMALÍA
#    - Hay que decirle más o menos qué % de datos raros esperamos
# ==============================================================================


# ==============================================================================
#  PASO 1 · IMPORTAR LIBRERÍAS
# ==============================================================================
import os                                               # para crear y abrir el .txt con la explicación del gráfico
import numpy as np                                      # cálculos con números
import matplotlib.pyplot as plt                         # gráficos

# ★ ESPECÍFICO DE ESTE MODELO
from sklearn.ensemble import IsolationForest            # el detector de anomalías


# ==============================================================================
#  PASO 2 · CONSEGUIR LOS DATOS
#  10 días x 24 horas = 240 lecturas del sensor.
#  Temperatura normal de una casa: unos 21°, más fresca de noche.
# ==============================================================================
np.random.seed(42)                                      # semilla: siempre los mismos datos

horas = np.arange(240)                                  # hora 0, 1, 2 ... 239
temperatura = 21 + 2 * np.sin(2 * np.pi * horas / 24)   # onda (seno) que se repite cada 24 h: sube de día, baja de noche (21° ± 2°)
temperatura += np.random.normal(0, 0.4, 240)            # pequeño ruido del sensor (±0.4°)

# Metemos 6 anomalías a propósito (el modelo NO sabe dónde están)
momentos_raros = [30, 75, 76, 140, 190, 220]            # horas en las que pondremos lecturas raras
temperatura[30] = 35      # pico de calor (¿fuego? ¿sol directo?)
temperatura[75] = 8       # ventana abierta en invierno
temperatura[76] = 9       # ...sigue abierta una hora más
temperatura[140] = 0      # el sensor falla y manda 0
temperatura[190] = 30     # otro pico de calor
temperatura[220] = 12     # bajada brusca

# El modelo solo recibe la temperatura (una columna -> reshape(-1, 1))
X = temperatura.reshape(-1, 1)                          # tabla de 240 filas x 1 columna

print(f"Tenemos {len(X)} lecturas del sensor")          # cuántas lecturas hay
print(f"Temperatura mínima: {temperatura.min():.1f}°   máxima: {temperatura.max():.1f}°")  # mínimo y máximo

# ★ NO hay "y" (no le decimos qué es raro) -> NO SEPARAMOS TRAIN / TEST


# ==============================================================================
#  PASO 3 · (no hace falta preparar nada más)
# ==============================================================================


# ==============================================================================
#  PASO 4 · CREAR EL MODELO               ★ ESPECÍFICO DE ESTE MODELO
#  contamination = qué % de datos creemos que son raros (aquí ~2,5%)
#                  Si lo subes, marcará más cosas como raras (falsas alarmas).
#                  Si lo bajas, se le pueden escapar anomalías de verdad.
#  n_estimators  = cuántos "árboles de cortes" usa (más = más fiable)
# ==============================================================================
modelo = IsolationForest(contamination=0.025, n_estimators=100, random_state=42)  # 2,5 % de raros esperados, 100 árboles


# ==============================================================================
#  PASO 5 · ENTRENAR                       ★ .fit(X) SIN y
# ==============================================================================
modelo.fit(X)                                           # aprende cómo son las lecturas "normales"


# ==============================================================================
#  PASO 6 · PREDECIR                       ★  1 = normal,  -1 = anomalía
# ==============================================================================
resultado = modelo.predict(X)                           # 1 o -1 para cada lectura
es_anomalia = resultado == -1                           # True donde el modelo ve algo raro

print(f"\nEl modelo ha encontrado {es_anomalia.sum()} lecturas raras:")  # sum cuenta los True
for h in horas[es_anomalia]:                            # recorremos solo las horas marcadas como raras
    dia, hora = divmod(h, 24)                           # divmod da (cociente, resto): día y hora dentro del día
    print(f"   Día {dia + 1}, {hora:02d}:00h  ->  {temperatura[h]:5.1f}°")  # 02d = 2 cifras con cero delante (07)

# ¿Una lectura nueva es rara?
print()                                                 # línea en blanco
for lectura in [21.5, 40]:                              # probamos una normal y una muy alta
    r = modelo.predict([[lectura]])[0]                  # predecimos esa lectura
    texto = "NORMAL" if r == 1 else "¡ANOMALÍA!"        # traducimos 1/-1 a texto
    print(f"Nueva lectura de {lectura}°  ->  {texto}")  # mostramos el resultado


# ==============================================================================
#  PASO 7 · EVALUAR
#  En este ejemplo SÍ sabemos dónde metimos las anomalías, así que
#  podemos comprobarlo (en la vida real normalmente no lo sabrías).
# ==============================================================================
encontradas = [h for h in momentos_raros if es_anomalia[h]]  # de las anomalías reales, cuáles ha marcado el modelo
print(f"\nDe las {len(momentos_raros)} anomalías que metimos, ha encontrado {len(encontradas)}")  # resumen


# ==============================================================================
#  PASO 8 · VISUALIZAR
# ==============================================================================
plt.figure(figsize=(13, 5))                             # ventana ancha
plt.plot(horas, temperatura, color="royalblue", alpha=0.7, label="Temperatura del sensor")  # línea azul con todas las lecturas
plt.scatter(horas[es_anomalia], temperatura[es_anomalia],  # puntos solo en las anomalías
            color="red", s=120, zorder=5, label="Anomalía detectada")  # rojos, grandes y por encima de la línea (zorder)
plt.title("Detección de anomalías en un sensor de temperatura (10 días)")  # título
plt.xlabel("Hora (desde el inicio)")                    # eje horizontal
plt.ylabel("Temperatura (°C)")                          # eje vertical
plt.legend()                                            # leyenda
plt.grid(alpha=0.3)                                     # cuadrícula
plt.tight_layout()                                      # ajusta márgenes


# ==============================================================================
#  EXPLICACIÓN DEL GRÁFICO EN UN .TXT  (se crea y se abre al ejecutar)
# ==============================================================================
explicacion = f"""EXPLICACIÓN DEL GRÁFICO · 05 DETECCIÓN DE ANOMALÍAS (ISOLATION FOREST)
=====================================================================

¿QUÉ SE VE?
- Eje horizontal: las horas desde que empezó a medir el sensor (0 a 239 = 10 días).
- Eje vertical: la temperatura medida (°C).
- Línea AZUL: todas las lecturas del sensor, una por hora.
  Tiene forma de "olas": 10 subidas y bajadas, una por día (más calor de día, más
  fresco de noche), alrededor de 21°.
- Puntos ROJOS: las lecturas que el modelo considera ANOMALÍAS (raras).

¿CÓMO SE INTERPRETA?
- Las anomalías son los "picos" que se salen claramente de la ola normal:
  subidas bruscas (30-35°) o caídas bruscas (0-12°).
- El modelo nunca supo dónde estaban: las ha encontrado solo porque esas lecturas
  quedan aisladas, lejos de todas las demás.
- Si un punto rojo cae en una zona normal, sería una FALSA ALARMA.
  Si un pico claro no tiene punto rojo, sería una anomalía que SE LE ESCAPÓ.
  Eso se ajusta con el parámetro "contamination".

RESULTADOS DE ESTA EJECUCIÓN
- Lecturas marcadas como raras: {es_anomalia.sum()}
- Anomalías metidas a propósito: {len(momentos_raros)}; encontradas: {len(encontradas)}
"""                                                     # texto con la explicación
ruta_txt = os.path.splitext(os.path.abspath(__file__))[0] + "_explicacion.txt"  # misma carpeta y nombre que este .py + _explicacion.txt
with open(ruta_txt, "w", encoding="utf-8") as archivo:  # crea el .txt
    archivo.write(explicacion)                          # escribe la explicación
print(f"\nExplicación del gráfico guardada en: {ruta_txt}")  # avisamos de dónde está
os.startfile(ruta_txt)                                  # abre el .txt en el Bloc de notas (Windows)

plt.show()                                              # muestra el gráfico
