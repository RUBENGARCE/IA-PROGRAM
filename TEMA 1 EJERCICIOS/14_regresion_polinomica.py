# ==============================================================================
#  EJEMPLO 14 · REGRESIÓN POLINÓMICA
#  Familia: APRENDIZAJE SUPERVISADO -> REGRESIÓN
# ------------------------------------------------------------------------------
#  ¿QUÉ HACE?
#    Predice un NÚMERO cuando la relación NO es una línea recta.
#    Aquí: el CONSUMO ELÉCTRICO de una casa según la TEMPERATURA de fuera.
#      - Mucho frío  -> calefacción -> consumo ALTO
#      - Temperatura agradable      -> consumo BAJO
#      - Mucho calor -> aire acondicionado -> consumo ALTO
#    Tiene forma de "U". Una recta NUNCA podría dibujar eso.
#
#  ¿CÓMO APRENDE?
#    Truco: inventa columnas nuevas (temperatura², temperatura³...) y luego
#    usa una regresión lineal normal. Con temperatura² ya puede hacer una U.
#
#  ★ LO ESPECIAL:
#    - El ajuste clave es el GRADO (degree):
#        grado 1 = recta
#        grado 2 = curva en U
#        grado 15 = curva loca que pasa por todos los puntos (¡sobreajuste!)
#    - Usamos un PIPELINE: une varios pasos en uno solo.
# ==============================================================================


# ==============================================================================
#  PASO 1 · IMPORTAR LIBRERÍAS
# ==============================================================================
import os                                         # para crear y abrir el .txt con la explicación del gráfico
import numpy as np                                # cálculos con números
import matplotlib.pyplot as plt                   # gráficos
from sklearn.model_selection import train_test_split  # separar entrenamiento y prueba
from sklearn.metrics import mean_absolute_error, r2_score  # métricas de regresión
from sklearn.linear_model import LinearRegression # regresión lineal

# ★ ESPECÍFICO DE ESTE MODELO
from sklearn.preprocessing import PolynomialFeatures, StandardScaler  # crear potencias y escalar
from sklearn.pipeline import make_pipeline        # unir varios pasos en uno


# ==============================================================================
#  PASO 2 · CONSEGUIR LOS DATOS
#  30 días: temperatura media del día y consumo de la casa en kWh
#  (Pocos datos a propósito: así se ve muy bien el sobreajuste del grado 15)
# ==============================================================================
np.random.seed(42)                                # semilla: siempre los mismos datos
temperatura = np.random.uniform(-5, 40, 30)       # 30 temperaturas entre -5° y 40°
consumo = 0.03 * (temperatura - 20) ** 2 + 5 + np.random.normal(0, 2.0, 30)  # forma de U con mínimo en 20° + ruido

X = temperatura.reshape(-1, 1)                    # tabla de 30 filas x 1 columna
y = consumo                                       # lo que queremos predecir


# ==============================================================================
#  PASO 3 · SEPARAR
# ==============================================================================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.4, random_state=1)  # 60 % entrenamiento, 40 % prueba


# ==============================================================================
#  PASO 4 · CREAR EL MODELO               ★ ESPECÍFICO DE ESTE MODELO
#  make_pipeline une tres pasos:
#    1) StandardScaler:     escala (si no, 40¹⁵ es un número gigantesco)
#    2) PolynomialFeatures: añade temperatura², temperatura³...
#    3) LinearRegression:   la regresión lineal de siempre
#  Probamos 3 grados distintos para comparar.
# ==============================================================================
def crear_modelo(grado):                          # función que crea un modelo del grado que le digamos
    return make_pipeline(StandardScaler(), PolynomialFeatures(degree=grado), LinearRegression())  # escalar -> potencias -> recta

modelos = {1: crear_modelo(1), 2: crear_modelo(2), 15: crear_modelo(15)}  # diccionario grado -> modelo


# ==============================================================================
#  PASO 5 + 7 · ENTRENAR Y EVALUAR CADA GRADO
#  Fíjate en la nota de ENTRENAMIENTO vs la de PRUEBA.
# ==============================================================================
resultados = {}                                   # guardamos las notas de cada grado para el .txt
print("Grado | R² entrenamiento | R² prueba | Error medio en prueba")  # cabecera
for grado, modelo in modelos.items():             # recorremos cada (grado, modelo)
    modelo.fit(X_train, y_train)                  # entrenamos
    r2_train = r2_score(y_train, modelo.predict(X_train))  # nota con los datos que ya conoce
    r2_test = r2_score(y_test, modelo.predict(X_test))     # nota con datos nuevos
    mae = mean_absolute_error(y_test, modelo.predict(X_test))  # error medio en kWh
    resultados[grado] = (r2_train, r2_test)       # guardamos las dos notas
    print(f"  {grado:3d} |      {r2_train:5.2f}       |   {r2_test:5.2f}   |   {mae:6.2f} kWh")  # fila de la tabla

print("\n  Grado 1:  la recta no sirve para una U (nota baja en los dos).")  # interpretación
print("  Grado 2:  ¡perfecto! Nota alta en los dos.")                       # interpretación
print("  Grado 15: nota PERFECTA en entrenamiento pero horrible en prueba = SOBREAJUSTE.")  # interpretación
print("            (Un R² negativo significa: peor que decir siempre la media.)")  # aclaración


# ==============================================================================
#  PASO 6 · PREDECIR con el bueno (grado 2)
# ==============================================================================
mejor = modelos[2]                                # nos quedamos con el de grado 2
print("\nPredicciones con grado 2:")              # título
for t in [0, 20, 35]:                             # tres temperaturas de ejemplo
    print(f"   Un día a {t:2d}° la casa gastará unos {mejor.predict([[t]])[0]:.1f} kWh")  # predicción


# ==============================================================================
#  PASO 8 · VISUALIZAR los tres grados
# ==============================================================================
curva_x = np.linspace(-5, 40, 300).reshape(-1, 1) # 300 temperaturas para dibujar curvas suaves
fig, ejes = plt.subplots(1, 3, figsize=(16, 5), sharey=True)  # tres gráficos con el mismo eje vertical
for ax, (grado, modelo), color in zip(ejes, modelos.items(), ["gray", "green", "red"]):  # un gráfico por grado
    ax.scatter(X_train, y_train, color="royalblue", alpha=0.7, label="Entrenamiento")  # puntos azules
    ax.scatter(X_test, y_test, color="orange", label="Prueba")  # puntos naranjas
    ax.plot(curva_x, modelo.predict(curva_x), color=color, linewidth=3)  # curva del modelo
    ax.set_ylim(0, 25)                            # fijamos el eje vertical de 0 a 25 (la curva de grado 15 se dispara)
    ax.set_title(f"Grado {grado}")                # título
    ax.set_xlabel("Temperatura exterior (°C)")    # eje horizontal
    ax.grid(alpha=0.3)                            # cuadrícula
ejes[0].set_ylabel("Consumo (kWh)")               # eje vertical en el primero
ejes[0].legend()                                  # leyenda en el primero
plt.suptitle("Grado 1 = demasiado simple · Grado 2 = justo · Grado 15 = demasiado complejo")  # título general
plt.tight_layout()                                # ajusta márgenes


# ==============================================================================
#  EXPLICACIÓN DEL GRÁFICO EN UN .TXT  (se crea y se abre al ejecutar)
# ==============================================================================
explicacion = f"""EXPLICACIÓN DEL GRÁFICO · 14 REGRESIÓN POLINÓMICA
=================================================

La ventana tiene TRES gráficos con los mismos datos y un modelo de distinto GRADO.

EN CADA GRÁFICO
- Eje horizontal: temperatura exterior (°C).
- Eje vertical: consumo eléctrico de la casa en el día (kWh).
- Puntos AZULES: días de ENTRENAMIENTO (el modelo aprende con ellos).
- Puntos NARANJAS: días de PRUEBA (el modelo no los ha visto).
- LÍNEA de color: la curva que ha aprendido el modelo (su predicción para cada temperatura).
- Los puntos forman una "U": mucho consumo con frío (calefacción) y con calor (aire
  acondicionado), y poco consumo hacia los 20°.

COMPARACIÓN
- GRADO 1 (gris, izquierda): es una RECTA. No puede doblarse para hacer la U, así que pasa
  lejos de casi todos los puntos. Es demasiado simple (SUBAJUSTE).
  R² entrenamiento {resultados[1][0]:.2f} | R² prueba {resultados[1][1]:.2f}
- GRADO 2 (verde, centro): una curva en U que sigue la forma real. Se acerca a los puntos
  azules Y a los naranjas. Es el modelo correcto.
  R² entrenamiento {resultados[2][0]:.2f} | R² prueba {resultados[2][1]:.2f}
- GRADO 15 (rojo, derecha): una curva "loca" que se retuerce para pasar por cada punto azul,
  pero entre ellos se dispara (sube o baja muchísimo, incluso fuera del gráfico) y falla con
  los naranjas. Se ha aprendido el ruido de memoria (SOBREAJUSTE).
  R² entrenamiento {resultados[15][0]:.2f} | R² prueba {resultados[15][1]:.2f}

IDEA CLAVE
- Que un modelo acierte mucho con los datos de entrenamiento NO significa que sea bueno.
  Lo importante es la nota con datos NUEVOS (prueba).
"""                                               # texto con la explicación
ruta_txt = os.path.splitext(os.path.abspath(__file__))[0] + "_explicacion.txt"  # misma carpeta y nombre que este .py + _explicacion.txt
with open(ruta_txt, "w", encoding="utf-8") as archivo:  # crea el .txt
    archivo.write(explicacion)                    # escribe la explicación
print(f"\nExplicación del gráfico guardada en: {ruta_txt}")  # avisamos de dónde está
os.startfile(ruta_txt)                            # abre el .txt en el Bloc de notas (Windows)

plt.show()                                        # muestra el gráfico
