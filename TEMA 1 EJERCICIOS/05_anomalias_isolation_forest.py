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
import numpy as np
import matplotlib.pyplot as plt

# ★ ESPECÍFICO DE ESTE MODELO
from sklearn.ensemble import IsolationForest


# ==============================================================================
#  PASO 2 · CONSEGUIR LOS DATOS
#  10 días x 24 horas = 240 lecturas del sensor.
#  Temperatura normal de una casa: unos 21°, más fresca de noche.
# ==============================================================================
np.random.seed(42)

horas = np.arange(240)                                  # hora 0, 1, 2 ... 239
temperatura = 21 + 2 * np.sin(2 * np.pi * horas / 24)   # sube de día, baja de noche
temperatura += np.random.normal(0, 0.4, 240)            # pequeño ruido del sensor

# Metemos 6 anomalías a propósito (el modelo NO sabe dónde están)
momentos_raros = [30, 75, 76, 140, 190, 220]
temperatura[30] = 35      # pico de calor (¿fuego? ¿sol directo?)
temperatura[75] = 8       # ventana abierta en invierno
temperatura[76] = 9
temperatura[140] = 0      # el sensor falla y manda 0
temperatura[190] = 30
temperatura[220] = 12

# El modelo solo recibe la temperatura (una columna -> reshape(-1, 1))
X = temperatura.reshape(-1, 1)

print(f"Tenemos {len(X)} lecturas del sensor")
print(f"Temperatura mínima: {temperatura.min():.1f}°   máxima: {temperatura.max():.1f}°")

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
modelo = IsolationForest(contamination=0.025, n_estimators=100, random_state=42)


# ==============================================================================
#  PASO 5 · ENTRENAR                       ★ .fit(X) SIN y
# ==============================================================================
modelo.fit(X)


# ==============================================================================
#  PASO 6 · PREDECIR                       ★  1 = normal,  -1 = anomalía
# ==============================================================================
resultado = modelo.predict(X)
es_anomalia = resultado == -1

print(f"\nEl modelo ha encontrado {es_anomalia.sum()} lecturas raras:")
for h in horas[es_anomalia]:
    dia, hora = divmod(h, 24)
    print(f"   Día {dia + 1}, {hora:02d}:00h  ->  {temperatura[h]:5.1f}°")

# ¿Una lectura nueva es rara?
print()
for lectura in [21.5, 40]:
    r = modelo.predict([[lectura]])[0]
    texto = "NORMAL" if r == 1 else "¡ANOMALÍA!"
    print(f"Nueva lectura de {lectura}°  ->  {texto}")


# ==============================================================================
#  PASO 7 · EVALUAR
#  En este ejemplo SÍ sabemos dónde metimos las anomalías, así que
#  podemos comprobarlo (en la vida real normalmente no lo sabrías).
# ==============================================================================
encontradas = [h for h in momentos_raros if es_anomalia[h]]
print(f"\nDe las {len(momentos_raros)} anomalías que metimos, ha encontrado {len(encontradas)}")


# ==============================================================================
#  PASO 8 · VISUALIZAR
# ==============================================================================
plt.figure(figsize=(13, 5))
plt.plot(horas, temperatura, color="royalblue", alpha=0.7, label="Temperatura del sensor")
plt.scatter(horas[es_anomalia], temperatura[es_anomalia],
            color="red", s=120, zorder=5, label="Anomalía detectada")
plt.title("Detección de anomalías en un sensor de temperatura (10 días)")
plt.xlabel("Hora (desde el inicio)")
plt.ylabel("Temperatura (°C)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
