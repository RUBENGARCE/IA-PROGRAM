# ==============================================================================
#  EJEMPLO 10 · RANDOM FOREST (BOSQUE ALEATORIO)
#  Familia: APRENDIZAJE SUPERVISADO -> CLASIFICACIÓN
# ------------------------------------------------------------------------------
#  ¿QUÉ HACE?
#    Lo mismo que el ejemplo 8: ¿HAY QUE REGAR LA PLANTA?
#
#  ¿CÓMO APRENDE?
#    Crea MUCHOS árboles de decisión (como el del ejemplo 2).
#    Cada árbol se entrena con un trozo distinto de los datos, elegido al azar.
#    Para decidir, TODOS VOTAN y gana la mayoría.
#
#  IDEA PARA TONTITOS:
#    Preguntar a 1 amigo puede salir mal. Preguntar a 100 amigos y hacer
#    caso a la mayoría casi siempre sale bien.
#
#  ★ LO ESPECIAL:
#    - No necesita escalar (los árboles solo comparan "mayor que / menor que").
#    - Te dice QUÉ DATO es más importante (feature_importances_).
#    - Es la mejor opción "por defecto" con datos en tabla.
# ==============================================================================


# ==============================================================================
#  PASO 1 · IMPORTAR LIBRERÍAS
# ==============================================================================
import os                                                # para crear y abrir el .txt con la explicación del gráfico
import numpy as np                                       # cálculos con números
import matplotlib.pyplot as plt                          # gráficos
from sklearn.model_selection import train_test_split     # separar entrenamiento y prueba
from sklearn.metrics import accuracy_score               # % de aciertos
from sklearn.tree import DecisionTreeClassifier          # para comparar

# ★ ESPECÍFICO DE ESTE MODELO
from sklearn.ensemble import RandomForestClassifier      # el bosque aleatorio


# ==============================================================================
#  PASO 2 · CONSEGUIR LOS DATOS  (los mismos que en los ejemplos 08 a 12)
#  ★ Añadimos una 3ª columna INÚTIL (el número de la maceta) para ver
#    si el bosque se da cuenta de que no sirve para nada.
# ==============================================================================
np.random.seed(42)                                       # semilla: siempre los mismos datos
humedad = np.random.uniform(0, 100, 400)                 # humedad del suelo (%)
temperatura = np.random.uniform(10, 40, 400)             # temperatura (°C)
regar = (humedad < 15 + 60 * np.sin((temperatura - 10) / 30 * np.pi)).astype(int)  # regla oculta con frontera curva
errores = np.random.rand(400) < 0.03                     # 3 % de ruido
regar[errores] = 1 - regar[errores]                      # invertimos esos casos
num_maceta = np.random.randint(1, 50, 400)               # no influye en nada

X = np.column_stack([humedad, temperatura, num_maceta])  # tabla 400 x 3
y = regar                                                # respuestas (0/1)
nombres = ["humedad", "temperatura", "num_maceta"]       # nombres de las columnas


# ==============================================================================
#  PASO 3 · SEPARAR (★ NO hace falta escalar)
# ==============================================================================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)  # 75 % / 25 %


# ==============================================================================
#  PASO 4 · CREAR EL MODELO               ★ ESPECÍFICO DE ESTE MODELO
#  n_estimators = cuántos árboles (más = mejor, pero más lento)
#  max_depth    = cuántas preguntas puede hacer cada árbol (None = sin límite)
#  max_features = cuántas columnas puede mirar cada árbol en cada pregunta
#                 ("sqrt" = solo unas pocas al azar, None = todas)
#                 Con solo 3 columnas va mejor dejarle mirarlas todas.
# ==============================================================================
modelo = RandomForestClassifier(n_estimators=200, max_depth=8, max_features=None, random_state=42)  # 200 árboles de hasta 8 niveles


# ==============================================================================
#  PASO 5 · ENTRENAR
# ==============================================================================
modelo.fit(X_train, y_train)                             # entrena los 200 árboles
print(f"El bosque tiene {len(modelo.estimators_)} árboles")  # estimators_ = lista con todos los árboles


# ==============================================================================
#  PASO 6 · PREDECIR
#  ★ Podemos ver cuántos árboles votan cada cosa
# ==============================================================================
predicciones = modelo.predict(X_test)                    # predicción del bosque (voto de la mayoría)

caso = np.array([[45, 30, 7]])                           # planta: 45 % humedad, 30°, maceta nº 7
votos = [arbol.predict(caso)[0] for arbol in modelo.estimators_]  # lo que vota cada árbol por separado (0 o 1)
print(f"\nPlanta con humedad 45%, 30°: {int(sum(votos))} árboles dicen REGAR, "  # suma de votos = cuántos dicen 1
      f"{len(votos) - int(sum(votos))} dicen NO REGAR")  # el resto dice 0


# ==============================================================================
#  PASO 7 · EVALUAR (y comparar con UN solo árbol)
# ==============================================================================
acierto = accuracy_score(y_test, predicciones)           # acierto del bosque
un_arbol = DecisionTreeClassifier(random_state=42).fit(X_train, y_train)  # un único árbol para comparar
acierto_arbol = accuracy_score(y_test, un_arbol.predict(X_test))  # acierto del árbol solo
print(f"\nUn solo árbol acierta: {acierto_arbol * 100:.1f}%")  # en %
print(f"El bosque acierta:     {acierto * 100:.1f}%")    # en %

# ★ ESPECÍFICO: importancia de cada dato
print("\n¿Qué dato le importa más al bosque?")           # título
for nombre, imp in sorted(zip(nombres, modelo.feature_importances_), key=lambda t: -t[1]):  # ordenado de mayor a menor importancia
    print(f"   {nombre:12s} {'█' * int(imp * 50)} {imp * 100:.0f}%")  # barra de texto con bloques "█" proporcional a la importancia
print("   -> ¡Ha descubierto solo que el número de maceta casi no sirve!")  # conclusión
print("      (no llega a 0 porque, por casualidad, el ruido a veces parece una pista)")  # aclaración


# ==============================================================================
#  PASO 8 · VISUALIZAR
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))    # dos gráficos lado a lado

xx, yy = np.meshgrid(np.linspace(0, 100, 200), np.linspace(10, 40, 200))  # rejilla 200x200
rejilla = np.column_stack([xx.ravel(), yy.ravel(), np.full(xx.size, 25)])  # añadimos la 3ª columna fija (maceta 25) porque el modelo la espera
zz = modelo.predict_proba(rejilla)[:, 1].reshape(xx.shape)  # probabilidad de regar en cada punto
ax1.contourf(xx, yy, zz, levels=20, cmap="RdYlBu_r", alpha=0.6)  # fondo coloreado por probabilidad
ax1.scatter(humedad, temperatura, c=y, cmap="RdYlBu_r", edgecolors="k", s=15)  # datos reales
ax1.set_title(f"Random Forest (acierto {acierto * 100:.0f}%)")  # título
ax1.set_xlabel("Humedad (%)")                            # eje horizontal
ax1.set_ylabel("Temperatura (°C)")                       # eje vertical

ax2.barh(nombres, modelo.feature_importances_ * 100, color=["royalblue", "orange", "gray"])  # barras horizontales con la importancia en %
ax2.set_title("Importancia de cada dato (%)")            # título
ax2.grid(alpha=0.3, axis="x")                            # cuadrícula vertical

plt.tight_layout()                                       # ajusta márgenes


# ==============================================================================
#  EXPLICACIÓN DEL GRÁFICO EN UN .TXT  (se crea y se abre al ejecutar)
# ==============================================================================
imp = dict(zip(nombres, modelo.feature_importances_ * 100))  # importancia de cada columna en %
explicacion = f"""EXPLICACIÓN DEL GRÁFICO · 10 RANDOM FOREST (BOSQUE ALEATORIO)
=============================================================

La ventana tiene DOS gráficos.

GRÁFICO IZQUIERDO: LA FRONTERA DEL BOSQUE
- Eje horizontal: humedad del suelo (%).   Eje vertical: temperatura (°C).
- PUNTOS: las mediciones reales. ROJO = había que REGAR, AZUL = NO regar.
- FONDO: la probabilidad de REGAR según el bosque, que es el % de árboles que votan REGAR.
    Rojo = casi todos votan REGAR.  Azul = casi todos votan NO REGAR.  Amarillo = votación reñida.
- La frontera tiene forma "escalonada", hecha de trozos rectos horizontales y verticales:
  cada árbol solo hace preguntas del tipo "¿humedad < X?" o "¿temperatura < Y?".
  Al juntar 200 árboles, los escalones dibujan bastante bien la "montaña" curva real.

GRÁFICO DERECHO: IMPORTANCIA DE CADA DATO
- Cada barra indica cuánto ha usado el bosque esa columna para decidir.
- humedad: {imp['humedad']:.0f} %   temperatura: {imp['temperatura']:.0f} %   num_maceta: {imp['num_maceta']:.0f} %
- El número de maceta lo metimos a propósito y NO influye en nada. El bosque lo ha descubierto
  solo: su barra (gris) es mucho más pequeña.

RESULTADOS DE ESTA EJECUCIÓN
- Un solo árbol acierta: {acierto_arbol * 100:.1f} %
- El bosque (200 árboles) acierta: {acierto * 100:.1f} %
"""                                                      # texto con la explicación
ruta_txt = os.path.splitext(os.path.abspath(__file__))[0] + "_explicacion.txt"  # misma carpeta y nombre que este .py + _explicacion.txt
with open(ruta_txt, "w", encoding="utf-8") as archivo:   # crea el .txt
    archivo.write(explicacion)                           # escribe la explicación
print(f"\nExplicación del gráfico guardada en: {ruta_txt}")  # avisamos de dónde está
os.startfile(ruta_txt)                                   # abre el .txt en el Bloc de notas (Windows)

plt.show()                                               # muestra el gráfico
