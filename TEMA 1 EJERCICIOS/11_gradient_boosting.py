# ==============================================================================
#  EJEMPLO 11 · GRADIENT BOOSTING
#  Familia: APRENDIZAJE SUPERVISADO -> CLASIFICACIÓN
# ------------------------------------------------------------------------------
#  ¿QUÉ HACE?
#    Lo mismo que el ejemplo 8: ¿HAY QUE REGAR LA PLANTA?
#
#  ¿CÓMO APRENDE?
#    También usa muchos árboles, pero EN FILA (no a la vez como Random Forest):
#      Árbol 1: lo intenta.
#      Árbol 2: se fija en lo que falló el 1 e intenta corregirlo.
#      Árbol 3: corrige lo que aún fallan el 1 y el 2...
#    Cada árbol es pequeño y "tonto", pero juntos son muy listos.
#
#  IDEA PARA TONTITOS:
#    Como un examen que corriges, repasas SOLO lo que fallaste, vuelves a
#    hacer el examen, repasas lo que aún fallas... y así 100 veces.
#
#  RANDOM FOREST vs GRADIENT BOOSTING:
#    Random Forest     -> 100 árboles A LA VEZ, votan.
#    Gradient Boosting -> 100 árboles EN FILA, cada uno corrige al anterior.
# ==============================================================================


# ==============================================================================
#  PASO 1 · IMPORTAR LIBRERÍAS
# ==============================================================================
import os                                         # para crear y abrir el .txt con la explicación del gráfico
import numpy as np                                # cálculos con números
import matplotlib.pyplot as plt                   # gráficos
from sklearn.model_selection import train_test_split  # separar entrenamiento y prueba
from sklearn.metrics import accuracy_score        # % de aciertos

# ★ ESPECÍFICO DE ESTE MODELO
from sklearn.ensemble import GradientBoostingClassifier  # árboles en fila que se corrigen


# ==============================================================================
#  PASO 2 · CONSEGUIR LOS DATOS  (los mismos que en los ejemplos 08 a 12)
# ==============================================================================
np.random.seed(42)                                # semilla: siempre los mismos datos
humedad = np.random.uniform(0, 100, 400)          # humedad del suelo (%)
temperatura = np.random.uniform(10, 40, 400)      # temperatura (°C)
regar = (humedad < 15 + 60 * np.sin((temperatura - 10) / 30 * np.pi)).astype(int)  # regla oculta con frontera curva
errores = np.random.rand(400) < 0.03              # 3 % de ruido
regar[errores] = 1 - regar[errores]               # invertimos esos casos

X = np.column_stack([humedad, temperatura])       # tabla 400 x 2
y = regar                                         # respuestas (0/1)


# ==============================================================================
#  PASO 3 · SEPARAR (★ NO hace falta escalar, son árboles)
# ==============================================================================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)  # 75 % / 25 %


# ==============================================================================
#  PASO 4 · CREAR EL MODELO               ★ ESPECÍFICO DE ESTE MODELO
#  n_estimators  = cuántos árboles en fila
#  learning_rate = cuánto corrige cada árbol (pequeño = más lento pero más fino)
#  max_depth     = tamaño de cada árbol (en boosting se usan árboles pequeños: 2-4)
# ==============================================================================
modelo = GradientBoostingClassifier(              # creamos el modelo
    n_estimators=100,                             # 100 árboles en fila
    learning_rate=0.1,                            # cada árbol corrige un 10 %
    max_depth=3,                                  # árboles pequeños (3 niveles)
    random_state=42,                              # resultados siempre iguales
)                                                 # fin de la llamada


# ==============================================================================
#  PASO 5 · ENTRENAR
# ==============================================================================
modelo.fit(X_train, y_train)                      # entrena los 100 árboles, uno detrás de otro


# ==============================================================================
#  PASO 6 · PREDECIR
# ==============================================================================
predicciones = modelo.predict(X_test)             # predicción para los datos de prueba
prob = modelo.predict_proba([[45, 30]])[0, 1]     # probabilidad de regar para 45 % de humedad y 30°
print(f"Planta con humedad 45%, 30°: probabilidad de regar {prob * 100:.0f}%")  # en %


# ==============================================================================
#  PASO 7 · EVALUAR
#  ★ ESPECÍFICO: staged_predict nos deja ver la nota DESPUÉS DE CADA ÁRBOL.
#    Así vemos cómo va mejorando al añadir árboles.
# ==============================================================================
acierto = accuracy_score(y_test, predicciones)    # acierto final
print(f"\nCon 100 árboles acierta el {acierto * 100:.1f}%")  # en %

notas = [accuracy_score(y_test, p) * 100 for p in modelo.staged_predict(X_test)]  # nota tras 1 árbol, tras 2, ..., tras 100
for n in [1, 5, 10, 25, 50, 100]:                 # mostramos algunas
    print(f"   Con {n:3d} árboles: {notas[n - 1]:.1f}%")  # n - 1 porque las listas empiezan en la posición 0


# ==============================================================================
#  PASO 8 · VISUALIZAR
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))  # dos gráficos lado a lado

xx, yy = np.meshgrid(np.linspace(0, 100, 200), np.linspace(10, 40, 200))  # rejilla 200x200
zz = modelo.predict_proba(np.column_stack([xx.ravel(), yy.ravel()]))[:, 1].reshape(xx.shape)  # probabilidad de regar en cada punto
ax1.contourf(xx, yy, zz, levels=20, cmap="RdYlBu_r", alpha=0.6)  # fondo coloreado por probabilidad
ax1.scatter(humedad, temperatura, c=y, cmap="RdYlBu_r", edgecolors="k", s=15)  # datos reales
ax1.set_title(f"Gradient Boosting (acierto {acierto * 100:.0f}%)")  # título
ax1.set_xlabel("Humedad (%)")                     # eje horizontal
ax1.set_ylabel("Temperatura (°C)")                # eje vertical

ax2.plot(range(1, 101), notas, color="green", linewidth=2)  # línea con la nota según el número de árboles
ax2.set_title("La nota sube a medida que se añaden árboles")  # título
ax2.set_xlabel("Número de árboles")               # eje horizontal
ax2.set_ylabel("Acierto (%)")                     # eje vertical
ax2.grid(alpha=0.3)                               # cuadrícula

plt.tight_layout()                                # ajusta márgenes


# ==============================================================================
#  EXPLICACIÓN DEL GRÁFICO EN UN .TXT  (se crea y se abre al ejecutar)
# ==============================================================================
explicacion = f"""EXPLICACIÓN DEL GRÁFICO · 11 GRADIENT BOOSTING
==============================================

La ventana tiene DOS gráficos.

GRÁFICO IZQUIERDO: LA FRONTERA DE DECISIÓN
- Eje horizontal: humedad del suelo (%).   Eje vertical: temperatura (°C).
- PUNTOS: las mediciones reales. ROJO = había que REGAR, AZUL = NO regar.
- FONDO: la probabilidad de REGAR que calcula el modelo en cada zona.
    Rojo = muy probable REGAR.  Azul = muy probable NO REGAR.  Amarillo = duda.
- Igual que en Random Forest, la frontera está hecha de escalones (son árboles), pero
  al sumar 100 árboles que se corrigen unos a otros sigue muy bien la "montaña" curva.

GRÁFICO DERECHO: CÓMO MEJORA AL AÑADIR ÁRBOLES
- Eje horizontal: cuántos árboles se han sumado (de 1 a 100).
- Eje vertical: el % de aciertos con los datos de prueba.
- Con 1 solo árbol pequeño la nota es baja. Cada árbol nuevo corrige errores de los
  anteriores, así que la línea SUBE rápido al principio.
- Después se aplana: llega un punto en que añadir más árboles casi no mejora nada.
  Si siguiera añadiendo muchísimos, podría empezar a bajar (se aprendería el ruido).

RESULTADOS DE ESTA EJECUCIÓN
- Con 1 árbol: {notas[0]:.1f} %   con 10: {notas[9]:.1f} %   con 100: {notas[99]:.1f} %
"""                                               # texto con la explicación
ruta_txt = os.path.splitext(os.path.abspath(__file__))[0] + "_explicacion.txt"  # misma carpeta y nombre que este .py + _explicacion.txt
with open(ruta_txt, "w", encoding="utf-8") as archivo:  # crea el .txt
    archivo.write(explicacion)                    # escribe la explicación
print(f"\nExplicación del gráfico guardada en: {ruta_txt}")  # avisamos de dónde está
os.startfile(ruta_txt)                            # abre el .txt en el Bloc de notas (Windows)

plt.show()                                        # muestra el gráfico
