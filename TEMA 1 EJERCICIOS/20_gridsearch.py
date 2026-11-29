# ==============================================================================
#  EJEMPLO 20 · GRIDSEARCH: BUSCAR LOS MEJORES AJUSTES AUTOMÁTICAMENTE
#  Tema práctico: ¿QUÉ VALORES PONGO EN max_depth, n_estimators, C...?
# ------------------------------------------------------------------------------
#  ¿QUÉ HACE?
#    En los ejemplos anteriores elegíamos los ajustes "a ojo" (max_depth=3,
#    K=15...). GridSearch prueba TODAS las combinaciones que le digas y se
#    queda con la mejor, usando validación cruzada (ejemplo 19).
#
#  EJEMPLO:
#    max_depth    en [2, 4, 6, 10, None]   -> 5 opciones
#    n_estimators en [10, 50, 100, 200]    -> 4 opciones
#    Total: 5 x 4 = 20 combinaciones, cada una examinada 5 veces = 100 pruebas.
#
#  IDEA PARA TONTITOS:
#    Como probar todas las combinaciones de temperatura y tiempo del horno
#    hasta que el bizcocho sale perfecto... pero lo hace el ordenador.
#
#  ★ CUIDADO: cuantas más opciones, más tarda (se multiplican).
# ==============================================================================


# ==============================================================================
#  PASO 1 · IMPORTAR LIBRERÍAS
# ==============================================================================
import os                                         # para crear y abrir el .txt con la explicación del gráfico
import numpy as np                                # cálculos con números
import pandas as pd                               # tablas de datos
import matplotlib.pyplot as plt                   # gráficos
from sklearn.model_selection import train_test_split  # separar entrenamiento y prueba
from sklearn.metrics import accuracy_score        # % de aciertos
from sklearn.ensemble import RandomForestClassifier  # el modelo que vamos a ajustar

# ★ ESPECÍFICO DE ESTE EJEMPLO
from sklearn.model_selection import GridSearchCV  # búsqueda en rejilla con validación cruzada


# ==============================================================================
#  PASO 2 · CONSEGUIR LOS DATOS  (los de la planta, ejemplos 08 a 12)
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
#  PASO 3 · SEPARAR
#  GridSearch usa SOLO los datos de entrenamiento para elegir.
#  Los de prueba los guardamos para el examen final (que no haga trampas).
# ==============================================================================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)  # 75 % / 25 %


# ==============================================================================
#  PASO 4 · DEFINIR LA "REJILLA" DE OPCIONES  ★ ESPECÍFICO DE ESTE EJEMPLO
# ==============================================================================
opciones = {                                      # diccionario ajuste -> valores a probar
    "max_depth": [2, 4, 6, 10, None],             # profundidades (None = sin límite)
    "n_estimators": [10, 50, 100, 200],           # número de árboles
}                                                 # fin del diccionario
total = len(opciones["max_depth"]) * len(opciones["n_estimators"])  # 5 x 4 = 20 combinaciones
print(f"Vamos a probar {total} combinaciones x 5 vueltas = {total * 5} entrenamientos")  # aviso

buscador = GridSearchCV(                          # creamos el buscador
    RandomForestClassifier(random_state=42),      # modelo base
    param_grid=opciones,                          # la rejilla de opciones
    cv=5,                    # validación cruzada de 5 vueltas
    scoring="accuracy",      # criterio: % de aciertos
    n_jobs=-1,               # usa todos los núcleos del procesador
)                                                 # fin de la llamada


# ==============================================================================
#  PASO 5 · ENTRENAR (aquí prueba todas las combinaciones)
# ==============================================================================
buscador.fit(X_train, y_train)                    # prueba las 20 combinaciones x 5 vueltas


# ==============================================================================
#  PASO 6 · VER EL RESULTADO
# ==============================================================================
print(f"\n🏆 Mejores ajustes: {buscador.best_params_}")  # la combinación ganadora
print(f"   Nota media en validación cruzada: {buscador.best_score_ * 100:.1f}%")  # su nota media

# buscador.best_estimator_ es el modelo YA entrenado con los mejores ajustes
mejor_modelo = buscador.best_estimator_           # lo guardamos en una variable


# ==============================================================================
#  PASO 7 · EXAMEN FINAL con los datos que GridSearch nunca vio
# ==============================================================================
acierto = accuracy_score(y_test, mejor_modelo.predict(X_test))  # nota con los datos de prueba
print(f"   Nota en el examen final:          {acierto * 100:.1f}%")  # en %

# Tabla con todas las combinaciones
tabla = pd.DataFrame(buscador.cv_results_)        # todos los resultados como tabla
tabla = tabla[["param_max_depth", "param_n_estimators", "mean_test_score"]]  # nos quedamos con 3 columnas
tabla["param_max_depth"] = tabla["param_max_depth"].map(str)  # pasamos la profundidad a texto: str(None) = "None" (con pandas 3, astype(str) dejaba None como hueco y el programa fallaba)
tabla["mean_test_score"] = (tabla["mean_test_score"] * 100).round(1)  # nota en % con 1 decimal
print("\nTop 5 combinaciones:")                   # título
print(tabla.sort_values("mean_test_score", ascending=False).head().to_string(index=False))  # ordenadas de mejor a peor, las 5 primeras


# ==============================================================================
#  PASO 8 · VISUALIZAR: mapa de calor de todas las combinaciones
# ==============================================================================
mapa = tabla.pivot(index="param_max_depth", columns="param_n_estimators", values="mean_test_score")  # tabla cruzada: filas = profundidad, columnas = árboles
mapa = mapa.loc[["2", "4", "6", "10", "None"]]    # ordenamos las filas de menor a mayor profundidad

plt.figure(figsize=(8, 5))                        # ventana de 8 x 5
plt.imshow(mapa.values, cmap="YlGn", aspect="auto")  # dibuja la tabla como imagen de colores (amarillo -> verde)
plt.colorbar(label="Acierto medio (%)")           # barra de colores
plt.xticks(range(len(mapa.columns)), mapa.columns)  # etiquetas del eje horizontal (nº de árboles)
plt.yticks(range(len(mapa.index)), mapa.index)    # etiquetas del eje vertical (profundidad)
for i in range(mapa.shape[0]):                    # para cada fila...
    for j in range(mapa.shape[1]):                # ...y cada columna
        plt.text(j, i, f"{mapa.values[i, j]:.1f}", ha="center", va="center")  # escribimos la nota en la casilla
plt.xlabel("n_estimators (número de árboles)")    # eje horizontal
plt.ylabel("max_depth (profundidad)")             # eje vertical
plt.title("GridSearch: nota de cada combinación (más verde = mejor)")  # título
plt.tight_layout()                                # ajusta márgenes


# ==============================================================================
#  EXPLICACIÓN DEL GRÁFICO EN UN .TXT  (se crea y se abre al ejecutar)
# ==============================================================================
explicacion = f"""EXPLICACIÓN DEL GRÁFICO · 20 GRIDSEARCH
======================================

¿QUÉ SE VE?
- Un MAPA DE CALOR: una tabla en la que cada casilla está coloreada según su valor.
- Columnas (eje horizontal): n_estimators = cuántos árboles tiene el bosque (10, 50, 100, 200).
- Filas (eje vertical): max_depth = cuántas preguntas puede hacer cada árbol (2, 4, 6, 10 o sin límite).
- Cada CASILLA es una combinación de esos dos ajustes. El número de dentro es el acierto
  medio (%) que sacó esa combinación en la validación cruzada de 5 vueltas.
- COLOR: más VERDE = mejor nota; más AMARILLO = peor nota. La barra de la derecha da la escala.

¿CÓMO SE INTERPRETA?
- La fila de profundidad 2 suele ser la más amarilla: árboles tan simples no pueden
  dibujar la frontera curva (SUBAJUSTE), da igual cuántos pongas.
- Al bajar a profundidades mayores, el color se vuelve verde: el modelo ya puede aprender la forma.
- Moverse a la derecha (más árboles) suele mejorar un poco, pero llega un punto en que
  casi no cambia: más árboles solo hacen que tarde más.
- La casilla más verde es la combinación que GridSearch ha elegido como la mejor.

RESULTADOS DE ESTA EJECUCIÓN
- Mejores ajustes: {buscador.best_params_}
- Nota media en validación cruzada: {buscador.best_score_ * 100:.1f} %
- Nota en el examen final (datos que GridSearch nunca vio): {acierto * 100:.1f} %
"""                                               # texto con la explicación
ruta_txt = os.path.splitext(os.path.abspath(__file__))[0] + "_explicacion.txt"  # misma carpeta y nombre que este .py + _explicacion.txt
with open(ruta_txt, "w", encoding="utf-8") as archivo:  # crea el .txt
    archivo.write(explicacion)                    # escribe la explicación
print(f"\nExplicación del gráfico guardada en: {ruta_txt}")  # avisamos de dónde está
os.startfile(ruta_txt)                            # abre el .txt en el Bloc de notas (Windows)

plt.show()                                        # muestra el gráfico
