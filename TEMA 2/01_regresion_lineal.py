# ==============================================================================
#  EJEMPLO 1 · REGRESIÓN LINEAL
#  Familia: APRENDIZAJE SUPERVISADO -> REGRESIÓN
# ------------------------------------------------------------------------------
#  ¿QUÉ HACE?
#    Predice un NÚMERO. Aquí: el PRECIO de una casa a partir de sus METROS.
#
#  ¿CÓMO APRENDE?
#    Le damos ejemplos con la respuesta correcta (metros -> precio) y busca
#    la LÍNEA RECTA que mejor pasa por todos los puntos:
#           precio = pendiente * metros + corte
#
#  IDEA PARA TONTITOS:
#    Es como dibujar a ojo una recta en una nube de puntos... pero con
#    matemáticas para que sea la mejor recta posible.
# ==============================================================================


# ==============================================================================
#  PASO 1 · IMPORTAR LIBRERÍAS
# ==============================================================================
import os                                            # para crear y abrir el .txt con la explicación del gráfico
import numpy as np                                   # cálculos con números (la abreviamos como "np")
import matplotlib.pyplot as plt                      # gráficos (la abreviamos como "plt")
from sklearn.model_selection import train_test_split # separar datos en entrenamiento y prueba
from sklearn.metrics import mean_absolute_error, r2_score  # medir aciertos

# ★ ESPECÍFICO DE ESTE MODELO: el algoritmo que vamos a usar
from sklearn.linear_model import LinearRegression    # la regresión lineal de scikit-learn


# ==============================================================================
#  PASO 2 · CONSEGUIR LOS DATOS
#  (Inventamos 100 casas. En la vida real vendrían de un Excel/CSV.)
# ==============================================================================
np.random.seed(42)                                   # semilla: para que siempre salgan los mismos números "aleatorios"

metros = np.random.randint(40, 200, 100)             # 100 números enteros al azar entre 40 y 199 (los m² de cada casa)
ruido = np.random.normal(0, 15000, 100)              # 100 números alrededor de 0 (±15.000 €): el mundo real no es perfecto
precio = metros * 2000 + 30000 + ruido               # regla "oculta": 2.000 € por m² + 30.000 € fijos + ruido

# X = lo que SABEMOS (entrada)   |   y = lo que queremos PREDECIR (salida)
# scikit-learn quiere X como tabla (filas x columnas), por eso reshape(-1, 1)
X = metros.reshape(-1, 1)                            # convierte la lista en una tabla de 100 filas y 1 columna (-1 = "las filas que hagan falta")
y = precio                                           # la respuesta correcta de cada casa

print("Primeras 5 casas (metros -> precio):")        # título
for m, p in zip(metros[:5], precio[:5]):             # zip junta las 5 primeras casas: (metros, precio) de dos en dos
    print(f"   {m:>4} m²  ->  {p:>10,.0f} €")         # :>4 = alinear a la derecha en 4 huecos; ,.0f = separador de miles y 0 decimales


# ==============================================================================
#  PASO 3 · SEPARAR EN ENTRENAMIENTO Y PRUEBA
#  80% para que aprenda, 20% para examinarle con casas que NUNCA ha visto.
# ==============================================================================
X_train, X_test, y_train, y_test = train_test_split( # reparte los datos al azar en 4 grupos
    X, y, test_size=0.2, random_state=42             # 20 % para prueba; random_state fija el reparto para que sea siempre igual
)                                                    # fin de la llamada
print(f"\nCasas para entrenar: {len(X_train)}  |  Casas para examinar: {len(X_test)}")  # len = cuántas hay en cada grupo


# ==============================================================================
#  PASO 4 · CREAR EL MODELO               ★ ESPECÍFICO DE ESTE MODELO
#  La regresión lineal casi no tiene "ajustes": se crea y listo.
# ==============================================================================
modelo = LinearRegression()                          # creamos el modelo vacío (todavía no sabe nada)


# ==============================================================================
#  PASO 5 · ENTRENAR  (el modelo "aprende")
#  .fit(entradas, respuestas)  -> busca la mejor recta
# ==============================================================================
modelo.fit(X_train, y_train)                         # aprende la recta usando solo las casas de entrenamiento

# ★ ESPECÍFICO: podemos ver la recta que ha aprendido
pendiente = modelo.coef_[0]                          # cuántos € sube el precio por cada m² más
corte = modelo.intercept_                            # precio cuando los metros valen 0 (dónde corta la recta el eje vertical)
print(f"\nRecta aprendida:  precio = {pendiente:,.0f} * metros + {corte:,.0f}")  # mostramos la fórmula aprendida
print("   (la regla real era 2.000 * metros + 30.000, ¡se acerca mucho!)")      # la comparamos con la regla real


# ==============================================================================
#  PASO 6 · PREDECIR
#  .predict(entradas)  -> devuelve lo que el modelo cree
# ==============================================================================
predicciones = modelo.predict(X_test)                # el modelo estima el precio de las casas de prueba

# Predecir una casa nueva de 120 m²
casa_nueva = [[120]]                                 # doble corchete: tabla de 1 fila y 1 columna
print(f"\nUna casa de 120 m² costaría unos {modelo.predict(casa_nueva)[0]:,.0f} €")  # [0] = la primera (y única) predicción


# ==============================================================================
#  PASO 7 · EVALUAR  (¿lo hace bien?)     ★ ESPECÍFICO DE REGRESIÓN
#  - MAE: de media, ¿cuántos euros se equivoca?  (cuanto MÁS BAJO, mejor)
#  - R² : de 0 a 1, ¿cuánto explica la recta?    (cuanto MÁS CERCA DE 1, mejor)
# ==============================================================================
mae = mean_absolute_error(y_test, predicciones)      # error medio en euros entre lo real y lo predicho
r2 = r2_score(y_test, predicciones)                  # nota de 0 a 1
print(f"\nError medio (MAE): {mae:,.0f} €")          # mostramos el MAE
print(f"Nota R²:           {r2:.2f}  (1 = perfecto)")  # mostramos el R² con 2 decimales


# ==============================================================================
#  PASO 8 · VISUALIZAR
# ==============================================================================
plt.figure(figsize=(8, 5))                           # crea una ventana de gráfico de 8 x 5 pulgadas
plt.scatter(X_train, y_train, color="royalblue", alpha=0.6, label="Casas de entrenamiento")  # puntos azules (alpha = transparencia)
plt.scatter(X_test, y_test, color="orange", label="Casas de prueba")  # puntos naranjas

linea_x = np.linspace(40, 200, 100).reshape(-1, 1)   # 100 valores de metros repartidos de 40 a 200, en forma de tabla
plt.plot(linea_x, modelo.predict(linea_x), color="red", linewidth=3, label="Recta aprendida")  # dibuja la recta del modelo

plt.title("Regresión lineal: precio según metros")   # título del gráfico
plt.xlabel("Metros cuadrados")                       # nombre del eje horizontal
plt.ylabel("Precio (€)")                             # nombre del eje vertical
plt.legend()                                         # muestra la leyenda (los "label" de arriba)
plt.grid(alpha=0.3)                                  # cuadrícula suave de fondo
plt.tight_layout()                                   # ajusta márgenes para que no se corte nada


# ==============================================================================
#  EXPLICACIÓN DEL GRÁFICO EN UN .TXT  (se crea y se abre al ejecutar)
# ==============================================================================
explicacion = f"""EXPLICACIÓN DEL GRÁFICO · 01 REGRESIÓN LINEAL
==============================================

¿QUÉ SE VE?
- Eje horizontal (X): los metros cuadrados de cada casa.
- Eje vertical (Y): el precio de la casa en euros.
- Puntos AZULES: las casas de ENTRENAMIENTO (80 %). Con ellas aprende el modelo.
- Puntos NARANJAS: las casas de PRUEBA (20 %). El modelo no las ha visto nunca;
  sirven para comprobar si acierta con casas nuevas.
- Línea ROJA: la recta que ha aprendido el modelo. Para cualquier número de metros,
  la altura de la recta es el precio que predice.

¿CÓMO SE INTERPRETA?
- La nube de puntos sube hacia la derecha: a más metros, más caro.
- La recta pasa por el "centro" de la nube: es la recta que menos se equivoca de media.
- Los puntos no están exactamente sobre la recta por el "ruido" (factores que no medimos:
  barrio, reformas, planta...). La distancia vertical de cada punto a la recta es el error.
- Si los puntos naranjas también quedan cerca de la recta, el modelo GENERALIZA bien.

RESULTADOS DE ESTA EJECUCIÓN
- Recta aprendida: precio = {pendiente:,.0f} × metros + {corte:,.0f}
  (la regla real con la que se inventaron los datos era 2.000 × metros + 30.000)
- Error medio (MAE): {mae:,.0f} €  -> de media se equivoca esa cantidad.
- Nota R²: {r2:.2f}  -> cuanto más cerca de 1, mejor explica la recta los precios.
"""                                                  # texto con la explicación (f""" permite meter variables entre llaves)
ruta_txt = os.path.splitext(os.path.abspath(__file__))[0] + "_explicacion.txt"  # misma carpeta y nombre que este .py, acabado en _explicacion.txt
with open(ruta_txt, "w", encoding="utf-8") as archivo:  # abre (o crea) el .txt para escribir, con tildes bien guardadas
    archivo.write(explicacion)                       # escribe la explicación dentro
print(f"\nExplicación del gráfico guardada en: {ruta_txt}")  # avisamos por pantalla de dónde está
os.startfile(ruta_txt)                               # abre el .txt con el programa predeterminado (Bloc de notas) — solo Windows

plt.show()                                           # muestra el gráfico (el programa espera aquí hasta que cierres la ventana)
