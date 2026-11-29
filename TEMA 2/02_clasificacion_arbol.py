# ==============================================================================
#  EJEMPLO 2 · CLASIFICACIÓN CON ÁRBOL DE DECISIÓN
#  Familia: APRENDIZAJE SUPERVISADO -> CLASIFICACIÓN
# ------------------------------------------------------------------------------
#  ¿QUÉ HACE?
#    Predice una CATEGORÍA (un SÍ o un NO, un tipo...).
#    Aquí: ¿ENCIENDO LA CALEFACCIÓN?  según la TEMPERATURA y la HORA.
#
#  ¿CÓMO APRENDE?
#    Se hace preguntas en forma de árbol:
#         ¿Temperatura < 18°?
#            ├── SÍ -> ¿Hora entre 7 y 23?  -> SÍ: ENCENDER / NO: APAGAR
#            └── NO -> APAGAR
#    El algoritmo descubre SOLO cuáles son las mejores preguntas.
#
#  DIFERENCIA CON EL EJEMPLO 1:
#    Regresión  -> responde un NÚMERO   (271.410 €)
#    Clasificación -> responde una CLASE (ENCENDER / APAGAR)
# ==============================================================================


# ==============================================================================
#  PASO 1 · IMPORTAR LIBRERÍAS
# ==============================================================================
import os                                            # para crear y abrir el .txt con la explicación del gráfico
import numpy as np                                   # cálculos con números
import matplotlib.pyplot as plt                      # gráficos
from sklearn.model_selection import train_test_split # separar datos en entrenamiento y prueba

# ★ ESPECÍFICO DE CLASIFICACIÓN: métricas para medir aciertos de categorías
from sklearn.metrics import accuracy_score, confusion_matrix  # % de aciertos y tabla de errores

# ★ ESPECÍFICO DE ESTE MODELO
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree  # el árbol, verlo como texto y dibujarlo


# ==============================================================================
#  PASO 2 · CONSEGUIR LOS DATOS
#  Inventamos 300 momentos del día con su temperatura y si la calefacción
#  estaba encendida (1) o apagada (0).
# ==============================================================================
np.random.seed(42)                                   # semilla: siempre los mismos números aleatorios

temperatura = np.random.uniform(5, 30, 300)          # 300 temperaturas decimales al azar de 5° a 30°
hora = np.random.randint(0, 24, 300)                 # 300 horas enteras al azar de 0 a 23 h

# Regla "oculta" que el modelo debe descubrir:
#   se enciende si hace frío (< 18°) Y estamos despiertos (7h a 23h)
encendida = ((temperatura < 18) & (hora >= 7) & (hora < 23)).astype(int)  # "&" = Y lógico; astype(int) convierte True/False en 1/0

# Metemos un 5% de errores (a veces alguien la enciende "porque sí")
errores = np.random.rand(300) < 0.05                 # True en ~5 % de las posiciones (rand da números entre 0 y 1)
encendida[errores] = 1 - encendida[errores]          # en esas posiciones invertimos el valor (1 -> 0, 0 -> 1)

# ★ Ahora X tiene DOS columnas (dos datos de entrada)
X = np.column_stack([temperatura, hora])             # pega las dos listas como columnas: tabla de 300 filas x 2 columnas
y = encendida                                        # 0 = APAGAR, 1 = ENCENDER

nombres_entradas = ["temperatura", "hora"]           # nombres de las columnas de X (para mostrar el árbol)
nombres_clases = ["APAGAR", "ENCENDER"]              # nombre de cada clase: posición 0 = APAGAR, 1 = ENCENDER

print("Primeros 5 ejemplos:")                        # título
for t, h, e in zip(temperatura[:5], hora[:5], encendida[:5]):  # recorre los 5 primeros ejemplos a la vez
    print(f"   {t:5.1f}°  a las {h:2d}h  ->  {nombres_clases[e]}")  # 5.1f = 5 huecos y 1 decimal; 2d = entero en 2 huecos


# ==============================================================================
#  PASO 3 · SEPARAR EN ENTRENAMIENTO Y PRUEBA
# ==============================================================================
X_train, X_test, y_train, y_test = train_test_split( # reparte los datos al azar
    X, y, test_size=0.2, random_state=42             # 80 % entrenamiento, 20 % prueba, reparto siempre igual
)                                                    # fin de la llamada


# ==============================================================================
#  PASO 4 · CREAR EL MODELO               ★ ESPECÍFICO DE ESTE MODELO
#  max_depth = cuántas preguntas seguidas puede hacer como máximo.
#    - Poco (1-2): demasiado simple, se equivoca mucho.
#    - Mucho (20): se aprende de memoria los datos (incluso los errores).
#    - 3 es un buen punto para este problema.
# ==============================================================================
modelo = DecisionTreeClassifier(max_depth=3, random_state=42)  # árbol con como mucho 3 niveles de preguntas


# ==============================================================================
#  PASO 5 · ENTRENAR
# ==============================================================================
modelo.fit(X_train, y_train)                         # el árbol aprende qué preguntas hacer

# ★ ESPECÍFICO: ¡el árbol se puede leer como un texto!
print("\nPreguntas que ha aprendido el árbol:")      # título
print(export_text(modelo, feature_names=nombres_entradas))  # imprime el árbol como texto con los nombres de las columnas


# ==============================================================================
#  PASO 6 · PREDECIR
# ==============================================================================
predicciones = modelo.predict(X_test)                # predice ENCENDER/APAGAR para los datos de prueba

# Probar casos nuevos: [temperatura, hora]
casos = [[12, 9], [12, 3], [25, 15]]                 # 12° a las 9h, 12° a las 3h, 25° a las 15h
for caso in casos:                                   # recorremos cada caso
    resultado = modelo.predict([caso])[0]            # predice ese caso (lo metemos en una lista porque espera una tabla)
    print(f"Si hace {caso[0]}° a las {caso[1]}h  ->  {nombres_clases[resultado]}")  # traducimos 0/1 a APAGAR/ENCENDER


# ==============================================================================
#  PASO 7 · EVALUAR                        ★ ESPECÍFICO DE CLASIFICACIÓN
#  - Accuracy (exactitud): % de veces que acierta.
#  - Matriz de confusión: tabla que dice EN QUÉ se equivoca.
#                       predijo APAGAR   predijo ENCENDER
#     era APAGAR      [   aciertos          fallos       ]
#     era ENCENDER    [   fallos            aciertos     ]
# ==============================================================================
acierto = accuracy_score(y_test, predicciones)       # proporción de aciertos (0 a 1)
print(f"\nAcierta el {acierto * 100:.0f}% de las veces")  # lo pasamos a % sin decimales

print("\nMatriz de confusión:")                      # título
print(confusion_matrix(y_test, predicciones))        # tabla 2x2 de aciertos y fallos


# ==============================================================================
#  PASO 8 · VISUALIZAR
#  Izquierda: los datos coloreados.  Derecha: el árbol dibujado.
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))  # una ventana con 2 gráficos lado a lado (ax1 izquierda, ax2 derecha)

colores = ["royalblue" if v == 0 else "orangered" for v in y]  # lista de colores: azul si APAGAR, rojo si ENCENDER
ax1.scatter(temperatura, hora, c=colores, alpha=0.7) # cada punto es un momento: temperatura (X) y hora (Y)
ax1.set_title("Azul = APAGAR   |   Rojo = ENCENDER") # título del gráfico izquierdo
ax1.set_xlabel("Temperatura (°C)")                   # eje horizontal
ax1.set_ylabel("Hora del día")                       # eje vertical
ax1.grid(alpha=0.3)                                  # cuadrícula suave

plot_tree(modelo, feature_names=nombres_entradas, class_names=nombres_clases,  # dibuja el árbol con nombres legibles
          filled=True, rounded=True, ax=ax2, fontsize=9)  # cajas coloreadas, esquinas redondeadas, en el gráfico derecho
ax2.set_title("El árbol de decisiones aprendido")    # título del gráfico derecho

plt.tight_layout()                                   # ajusta márgenes


# ==============================================================================
#  EXPLICACIÓN DEL GRÁFICO EN UN .TXT  (se crea y se abre al ejecutar)
# ==============================================================================
explicacion = f"""EXPLICACIÓN DEL GRÁFICO · 02 CLASIFICACIÓN CON ÁRBOL DE DECISIÓN
================================================================

La ventana tiene DOS gráficos.

GRÁFICO IZQUIERDO: LOS DATOS
- Eje horizontal: la temperatura (°C).
- Eje vertical: la hora del día (0 a 23).
- Cada punto es un momento del día:
    AZUL = la calefacción estaba APAGADA
    ROJO = la calefacción estaba ENCENDIDA
- Se ve un "rectángulo" rojo: temperaturas bajas (menos de 18°) y horas de 7 a 23.
  Esa es la regla oculta que el modelo tiene que descubrir.
- Los puntos de color "equivocado" sueltos son el 5 % de errores que metimos a propósito.

GRÁFICO DERECHO: EL ÁRBOL APRENDIDO
- Se lee de ARRIBA hacia ABAJO. Cada caja es una pregunta, por ejemplo "temperatura <= 18.0".
    Si la respuesta es SÍ (True) -> se baja por la rama IZQUIERDA.
    Si la respuesta es NO (False) -> se baja por la rama DERECHA.
- Dentro de cada caja:
    gini    = lo "mezclada" que está la caja (0 = todos del mismo tipo, perfecta).
    samples = cuántos ejemplos de entrenamiento llegan a esa caja.
    value   = cuántos son [APAGAR, ENCENDER].
    class   = la decisión que tomaría el árbol si se parara ahí.
- Color: naranja = tiende a APAGAR, azul = tiende a ENCENDER; cuanto más intenso, más seguro.
- Las cajas de abajo del todo (hojas) dan la respuesta final.

RESULTADOS DE ESTA EJECUCIÓN
- Acierto con datos de prueba: {acierto * 100:.0f} %.
"""                                                  # texto con la explicación (las variables entre llaves se sustituyen)
ruta_txt = os.path.splitext(os.path.abspath(__file__))[0] + "_explicacion.txt"  # misma carpeta y nombre que este .py + _explicacion.txt
with open(ruta_txt, "w", encoding="utf-8") as archivo:  # crea el .txt (con tildes bien guardadas)
    archivo.write(explicacion)                       # escribe la explicación
print(f"\nExplicación del gráfico guardada en: {ruta_txt}")  # avisamos de dónde está
os.startfile(ruta_txt)                               # abre el .txt en el Bloc de notas (Windows)

plt.show()                                           # muestra el gráfico
