# ==============================================================================
#  EJEMPLO 29 · HISTGRADIENTBOOSTING (el boosting moderno y rápido)
#  Familia: APRENDIZAJE SUPERVISADO -> REGRESIÓN (y clasificación)
# ------------------------------------------------------------------------------
#  ¿QUÉ HACE?
#    Predice el consumo eléctrico de una casa por hora (kWh) según la hora,
#    el día de la semana, la temperatura y si hay gente en casa.
#
#  ¿CÓMO APRENDE?
#    Como el Gradient Boosting del ejemplo 11 (árboles en fila que corrigen
#    los errores del anterior), pero:
#      - agrupa los valores en "cajitas" (histogramas) -> MUCHO más rápido
#      - acepta huecos (NaN) sin rellenarlos
#      - early_stopping: deja de añadir árboles cuando ya no mejora
#    Es la versión de scikit-learn de XGBoost / LightGBM, los modelos que
#    más competiciones de datos en tabla ganan.
#
#  IDEA PARA TONTITOS:
#    Un grupo de alumnos hace un examen por turnos. El primero responde, el
#    segundo SOLO repasa las preguntas que el primero falló, el tercero las
#    que siguen mal… Al final, juntando a todos, casi no hay fallos.
#
#  ★ LO ESPECIAL:
#    - learning_rate, max_iter, max_leaf_nodes: los ajustes clave.
#    - permutation_importance: qué columna importa más (sirve para CUALQUIER modelo).
# ==============================================================================


# ==============================================================================
#  PASO 1 · IMPORTAR LIBRERÍAS
# ==============================================================================
import os                                       # para crear y abrir el .txt con la explicación del gráfico
import time                                     # para medir tiempos
import numpy as np                              # cálculos con números
import matplotlib.pyplot as plt                 # gráficos
from sklearn.model_selection import train_test_split  # separar entrenamiento y prueba
from sklearn.metrics import mean_absolute_error, r2_score  # métricas de regresión
from sklearn.inspection import permutation_importance  # importancia por permutación
from sklearn.linear_model import LinearRegression  # para comparar
from sklearn.ensemble import RandomForestRegressor  # para comparar

# ★ ESPECÍFICO DE ESTE MODELO
from sklearn.ensemble import HistGradientBoostingRegressor  # boosting por histogramas


# ==============================================================================
#  PASO 2 · CONSEGUIR LOS DATOS (un año de lecturas horarias simuladas)
# ==============================================================================
rng = np.random.default_rng(11)                 # generador aleatorio con semilla 11
n = 8760                                        # 365 días x 24 horas
hora = np.tile(np.arange(24), n // 24)          # 0..23 repetido 365 veces
dia_semana = np.repeat(np.arange(365) % 7, 24)  # 0..6 (lunes..domingo), cada valor repetido 24 horas
dia_anio = np.repeat(np.arange(365), 24)        # día del año (0..364), repetido 24 horas
temperatura = 17 + 9 * np.sin((dia_anio - 110) / 365 * 2 * np.pi) + 5 * np.sin((hora - 9) / 24 * 2 * np.pi) \
              + rng.normal(0, 2, n)             # onda anual (invierno/verano) + onda diaria + ruido
gente_en_casa = ((hora >= 19) | (hora <= 8) | (dia_semana >= 5)).astype(int)  # 1 por la noche/mañana temprano o en fin de semana

consumo = (0.25                                 # consumo base
           + 0.6 * gente_en_casa                # más consumo si hay gente
           + 0.05 * np.clip(18 - temperatura, 0, None) ** 1.3     # calefacción
           + 0.06 * np.clip(temperatura - 25, 0, None) ** 1.4     # aire acondicionado
           + 0.5 * ((hora >= 20) & (hora <= 22))                  # cenas, tele…
           + rng.normal(0, 0.12, n)).clip(0.1)  # ruido; clip(0.1) evita consumos menores de 0,1

X = np.column_stack([hora, dia_semana, temperatura, gente_en_casa])  # tabla 8760 x 4
nombres = ["hora", "día_semana", "temperatura", "gente_en_casa"]  # nombres de las columnas
y = consumo                                     # lo que queremos predecir
X[rng.random(n) < 0.03, 2] = np.nan        # el sensor de temperatura falla a veces
print(f"{n} horas de datos  ·  {np.isnan(X[:, 2]).sum()} lecturas de temperatura vacías")  # resumen


# ==============================================================================
#  PASO 3 · PREPARAR (¡no hace falta escalar ni rellenar huecos!)
# ==============================================================================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)  # 75 % / 25 %


# ==============================================================================
#  PASO 4 · CREAR EL MODELO            ★ ESPECÍFICO
# ==============================================================================
modelo = HistGradientBoostingRegressor(         # creamos el modelo
    learning_rate=0.1,        # ★ paso de cada árbol (más bajo = más árboles, más fino)
    max_iter=500,             # ★ número máximo de árboles
    max_leaf_nodes=31,        # ★ complejidad de cada árbol
    early_stopping=True,      # ★ para solo cuando deja de mejorar
    validation_fraction=0.1,  # 10 % de los datos de entrenamiento se reservan para decidir cuándo parar
    random_state=0,           # resultados siempre iguales
)                                               # fin de la llamada


# ==============================================================================
#  PASO 5 · ENTRENAR
# ==============================================================================
t0 = time.perf_counter()                        # cronómetro en marcha
modelo.fit(X_train, y_train)                    # entrena
print(f"Entrenado en {time.perf_counter() - t0:.2f} s usando {modelo.n_iter_} árboles "
      f"(de un máximo de 500: early stopping)")  # tiempo y árboles usados


# ==============================================================================
#  PASO 6 · PREDECIR
# ==============================================================================
caso = np.array([[21, 2, 5.0, 1]])     # miércoles a las 21 h, 5 °C, gente en casa
print(f"Miércoles 21 h con 5 °C y gente en casa -> {modelo.predict(caso)[0]:.2f} kWh")  # predicción


# ==============================================================================
#  PASO 7 · EVALUAR Y COMPARAR
# ==============================================================================
print(f"\n{'Modelo':<24} {'MAE (kWh)':>10} {'R²':>6} {'tiempo':>8}")  # cabecera
X_train_lleno = np.where(np.isnan(X_train), np.nanmean(X_train, axis=0), X_train)  # para los otros modelos: huecos -> media de su columna
X_test_lleno = np.where(np.isnan(X_test), np.nanmean(X_train, axis=0), X_test)     # lo mismo en prueba (con la media de entrenamiento)
comparacion = {}                                # guardamos MAE y R² de cada modelo para el .txt
for nombre, m, xtr, xte in [                    # tres modelos a comparar
    ("Regresión lineal", LinearRegression(), X_train_lleno, X_test_lleno),
    ("Random Forest", RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=0), X_train_lleno, X_test_lleno),
    ("HistGradientBoosting", modelo, X_train, X_test),  # este usa los datos con huecos tal cual
]:
    t0 = time.perf_counter()                    # cronómetro
    m.fit(xtr, y_train)                         # entrena
    p = m.predict(xte)                          # predice
    comparacion[nombre] = (mean_absolute_error(y_test, p), r2_score(y_test, p))  # guarda métricas
    print(f"{nombre:<24} {comparacion[nombre][0]:10.3f} {comparacion[nombre][1]:6.2f} "
          f"{time.perf_counter() - t0:7.2f}s")  # fila de la tabla

imp = permutation_importance(modelo, X_test, y_test, n_repeats=5, random_state=0)  # desordena cada columna 5 veces y mide cuánto empeora
print("\nImportancia por permutación (cuánto empeora si desordeno esa columna):")  # título
for i in np.argsort(-imp.importances_mean):     # de más a menos importante
    print(f"   {nombres[i]:<15} {imp.importances_mean[i]:.3f}")  # nombre e importancia


# ==============================================================================
#  PASO 8 · VISUALIZAR
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))  # dos gráficos lado a lado
semana = slice(24 * 14, 24 * 21)                # horas de los días 14 a 20 del año (una semana de enero)
X_semana = np.column_stack([hora[semana], dia_semana[semana], temperatura[semana], gente_en_casa[semana]])  # datos de esa semana
ax1.plot(consumo[semana], label="real")         # consumo real hora a hora
ax1.plot(modelo.predict(X_semana), label="predicho", alpha=0.8)  # consumo predicho
ax1.set_title("Una semana de enero: real vs predicho")  # título
ax1.set_xlabel("hora de la semana")             # eje horizontal
ax1.set_ylabel("kWh")                           # eje vertical
ax1.legend()                                    # leyenda

ax2.plot(modelo.train_score_, label="entrenamiento")  # puntuación con datos de entrenamiento tras cada árbol
ax2.plot(modelo.validation_score_, label="validación")  # puntuación con datos de validación tras cada árbol
ax2.set_title("Puntuación al ir añadiendo árboles (early stopping)")  # título
ax2.set_xlabel("número de árboles")             # eje horizontal
ax2.legend()                                    # leyenda
plt.tight_layout()                              # ajusta márgenes


# ==============================================================================
#  EXPLICACIÓN DEL GRÁFICO EN UN .TXT  (se crea y se abre al ejecutar)
# ==============================================================================
tabla = "".join(f"- {n:<22} MAE {v[0]:.3f} kWh | R² {v[1]:.2f}\n" for n, v in comparacion.items())  # una línea por modelo
explicacion = f"""EXPLICACIÓN DEL GRÁFICO · 29 HISTGRADIENTBOOSTING
================================================

La ventana tiene DOS gráficos.

GRÁFICO IZQUIERDO: UNA SEMANA DE ENERO, REAL VS PREDICHO
- Eje horizontal: las 168 horas de una semana (0 = lunes 0:00 ... 167 = domingo 23:00).
- Eje vertical: el consumo eléctrico de la casa en esa hora (kWh).
- Línea AZUL ("real"): el consumo de verdad.
- Línea NARANJA ("predicho"): lo que predice el modelo.
- Se ve un patrón diario que se repite: consumo bajo de madrugada y a media mañana (no hay
  nadie), y picos por la noche, sobre todo de 20 a 22 h (cenas, tele...). El fin de semana
  (al final) el consumo es más alto durante el día porque hay gente en casa.
- Las dos líneas casi se tapan: el modelo ha aprendido muy bien el patrón.

GRÁFICO DERECHO: PUNTUACIÓN AL IR AÑADIENDO ÁRBOLES
- Eje horizontal: cuántos árboles lleva el modelo.
- Eje vertical: la puntuación (más alto = mejor; es el error con signo negativo).
- Línea de ENTRENAMIENTO: cómo de bien acierta con los datos que ya conoce.
- Línea de VALIDACIÓN: cómo de bien acierta con un 10 % de datos que se reservó para vigilar.
- Las dos suben rápido al principio y luego se aplanan. Cuando la de validación deja de
  mejorar, el "early stopping" corta el entrenamiento: por eso la línea acaba en
  {modelo.n_iter_} árboles y no en 500. Así se evita el sobreajuste y se ahorra tiempo.

RESULTADOS DE ESTA EJECUCIÓN
{tabla}"""                                      # texto con la explicación
ruta_txt = os.path.splitext(os.path.abspath(__file__))[0] + "_explicacion.txt"  # misma carpeta y nombre que este .py + _explicacion.txt
with open(ruta_txt, "w", encoding="utf-8") as archivo:  # crea el .txt
    archivo.write(explicacion)                  # escribe la explicación
print(f"\nExplicación del gráfico guardada en: {ruta_txt}")  # avisamos de dónde está
os.startfile(ruta_txt)                          # abre el .txt en el Bloc de notas (Windows)

plt.show()                                      # muestra el gráfico
