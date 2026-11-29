# ==============================================================================
#  EJEMPLO 9 · K VECINOS MÁS CERCANOS (KNN)
#  Familia: APRENDIZAJE SUPERVISADO -> CLASIFICACIÓN
# ------------------------------------------------------------------------------
#  ¿QUÉ HACE?
#    Lo mismo que el ejemplo 8: ¿HAY QUE REGAR LA PLANTA?
#
#  ¿CÓMO APRENDE?
#    ¡En realidad no aprende nada! Solo GUARDA todos los ejemplos.
#    Cuando llega un dato nuevo, busca los K más parecidos (los "vecinos")
#    y responde lo que diga la MAYORÍA.
#
#  IDEA PARA TONTITOS:
#    "Dime con quién andas y te diré quién eres."
#    Si de tus 5 vecinos, 4 riegan la planta... tú también.
#
#  ★ LO ESPECIAL:
#    - El ajuste clave es K (n_neighbors). Lo probamos con varios valores.
#    - Mide DISTANCIAS, así que ESCALAR es OBLIGATORIO.
# ==============================================================================


# ==============================================================================
#  PASO 1 · IMPORTAR LIBRERÍAS
# ==============================================================================
import os                                         # para crear y abrir el .txt con la explicación del gráfico
import numpy as np                                # cálculos con números
import matplotlib.pyplot as plt                   # gráficos
from sklearn.model_selection import train_test_split  # separar entrenamiento y prueba
from sklearn.metrics import accuracy_score        # % de aciertos
from sklearn.preprocessing import StandardScaler  # escalador

# ★ ESPECÍFICO DE ESTE MODELO
from sklearn.neighbors import KNeighborsClassifier  # clasificador de K vecinos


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
clases = ["NO REGAR", "REGAR"]                    # nombres de las clases


# ==============================================================================
#  PASO 3 · SEPARAR Y ESCALAR             ★ OBLIGATORIO EN KNN
#  Sin escalar, la humedad (0-100) pesaría mucho más que la temperatura (10-40)
#  al medir distancias.
# ==============================================================================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)  # 75 % / 25 %
escalador = StandardScaler()                      # creamos el escalador
X_train = escalador.fit_transform(X_train)        # aprende y aplica la escala en entrenamiento
X_test = escalador.transform(X_test)              # aplica la misma escala a prueba


# ==============================================================================
#  PASO 4 · CREAR EL MODELO               ★ ESPECÍFICO DE ESTE MODELO
#  Probamos varios K para ver cómo cambia:
#    K = 1  -> se fía de UN solo vecino: muy nervioso, le afecta el ruido
#    K = 15 -> pregunta a muchos: más tranquilo
#    K = 100 -> pregunta a demasiados: se vuelve "vago" y pierde detalle
# ==============================================================================
print("Probando distintos valores de K:")         # título
for k in [1, 5, 15, 50, 100]:                     # valores de K a probar
    prueba = KNeighborsClassifier(n_neighbors=k)  # modelo con k vecinos
    prueba.fit(X_train, y_train)                  # "entrena" (guarda los datos)
    print(f"   K = {k:3d}  ->  acierto {accuracy_score(y_test, prueba.predict(X_test)) * 100:.1f}%")  # nota con ese K

modelo = KNeighborsClassifier(n_neighbors=15)     # nos quedamos con K = 15


# ==============================================================================
#  PASO 5 · ENTRENAR  (en KNN solo guarda los datos)
# ==============================================================================
modelo.fit(X_train, y_train)                      # guarda los ejemplos de entrenamiento


# ==============================================================================
#  PASO 6 · PREDECIR
# ==============================================================================
predicciones = modelo.predict(X_test)             # predice cada dato de prueba

caso = [[45, 30]]                                 # planta con 45 % de humedad y 30°
caso_escalado = escalador.transform(caso)         # la escalamos
distancias, indices = modelo.kneighbors(caso_escalado, n_neighbors=5)   # ★ ver los vecinos: devuelve sus distancias y sus posiciones
votos = y_train[indices[0]]                       # respuesta (0/1) de cada uno de esos 5 vecinos
print(f"\nPlanta con humedad 45% y 30°: sus 5 vecinos más cercanos votan {votos.tolist()}")  # tolist = como lista normal
print(f"   ({votos.sum()} dicen REGAR, {5 - votos.sum()} dicen NO REGAR)")  # recuento de votos
print(f"   Con K=15 la respuesta es: {clases[modelo.predict(caso_escalado)[0]]}")  # respuesta con 15 vecinos


# ==============================================================================
#  PASO 7 · EVALUAR
# ==============================================================================
acierto = accuracy_score(y_test, predicciones)    # proporción de aciertos
print(f"\nCon K = 15 acierta el {acierto * 100:.1f}%")  # en %


# ==============================================================================
#  PASO 8 · VISUALIZAR: la frontera con K = 1, 15 y 100
# ==============================================================================
xx, yy = np.meshgrid(np.linspace(0, 100, 200), np.linspace(10, 40, 200))  # rejilla de 200x200 puntos
rejilla = escalador.transform(np.column_stack([xx.ravel(), yy.ravel()]))  # aplanada y escalada

notas_graficos = {}                               # guardamos la nota de cada K para el .txt
fig, ejes = plt.subplots(1, 3, figsize=(16, 5))   # tres gráficos lado a lado
for ax, k in zip(ejes, [1, 15, 100]):             # un gráfico para cada K
    m = KNeighborsClassifier(n_neighbors=k).fit(X_train, y_train)  # crea y entrena el modelo con ese K
    zz = m.predict(rejilla).reshape(xx.shape)     # decisión (0/1) en cada punto de la rejilla
    ax.contourf(xx, yy, zz, cmap="RdYlBu_r", alpha=0.4)  # colorea las zonas según la decisión
    ax.scatter(humedad, temperatura, c=y, cmap="RdYlBu_r", edgecolors="k", s=15)  # datos reales encima
    nota = accuracy_score(y_test, m.predict(X_test)) * 100  # acierto con ese K
    notas_graficos[k] = nota                      # la guardamos
    ax.set_title(f"K = {k}  (acierto {nota:.0f}%)")  # título del gráfico
    ax.set_xlabel("Humedad (%)")                  # eje horizontal
ejes[0].set_ylabel("Temperatura (°C)")            # eje vertical solo en el primero
plt.suptitle("KNN: con K pequeño la frontera es nerviosa, con K grande es demasiado simple")  # título general
plt.tight_layout()                                # ajusta márgenes


# ==============================================================================
#  EXPLICACIÓN DEL GRÁFICO EN UN .TXT  (se crea y se abre al ejecutar)
# ==============================================================================
explicacion = f"""EXPLICACIÓN DEL GRÁFICO · 09 K VECINOS MÁS CERCANOS (KNN)
=========================================================

La ventana tiene TRES gráficos iguales, pero con un valor de K distinto (1, 15 y 100).

EN CADA GRÁFICO
- Eje horizontal: humedad del suelo (%).   Eje vertical: temperatura (°C).
- PUNTOS: las 400 mediciones reales. ROJO = había que REGAR, AZUL = NO regar.
- FONDO: lo que decidiría el modelo en cada zona.
    Zona roja = REGAR.   Zona azul = NO REGAR.
  El borde entre las dos zonas es la FRONTERA de decisión.

COMPARACIÓN DE LOS TRES
- K = 1 (izquierda): cada punto decide según su ÚNICO vecino más cercano. La frontera
  es muy "nerviosa", con islas pequeñas alrededor de los puntos de ruido. Se aprende
  los errores de memoria (SOBREAJUSTE). Acierto: {notas_graficos[1]:.0f} %.
- K = 15 (centro): pregunta a 15 vecinos. La frontera es suave y sigue bien la forma de
  "montaña" de los datos reales. Es el punto de equilibrio. Acierto: {notas_graficos[15]:.0f} %.
- K = 100 (derecha): pregunta a demasiados vecinos. La frontera se vuelve demasiado
  simple y pierde la forma de la montaña (SUBAJUSTE). Acierto: {notas_graficos[100]:.0f} %.

IDEA CLAVE
- KNN sí sabe hacer fronteras CURVAS (a diferencia de la regresión logística del ejemplo 08).
- Elegir bien K es lo más importante en este algoritmo.
"""                                               # texto con la explicación
ruta_txt = os.path.splitext(os.path.abspath(__file__))[0] + "_explicacion.txt"  # misma carpeta y nombre que este .py + _explicacion.txt
with open(ruta_txt, "w", encoding="utf-8") as archivo:  # crea el .txt
    archivo.write(explicacion)                    # escribe la explicación
print(f"\nExplicación del gráfico guardada en: {ruta_txt}")  # avisamos de dónde está
os.startfile(ruta_txt)                            # abre el .txt en el Bloc de notas (Windows)

plt.show()                                        # muestra el gráfico
