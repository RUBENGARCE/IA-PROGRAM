# ==============================================================================
#  EJEMPLO 12 · SVM (MÁQUINA DE SOPORTE VECTORIAL)
#  Familia: APRENDIZAJE SUPERVISADO -> CLASIFICACIÓN
# ------------------------------------------------------------------------------
#  ¿QUÉ HACE?
#    Lo mismo que el ejemplo 8: ¿HAY QUE REGAR LA PLANTA?
#
#  ¿CÓMO APRENDE?
#    Busca la "CARRETERA MÁS ANCHA" posible que separe los dos grupos.
#    Los puntos que tocan el borde de la carretera se llaman
#    "vectores de soporte" (de ahí el nombre): son los únicos que importan.
#
#  EL TRUCO DEL KERNEL:
#    Si los grupos no se pueden separar con una recta, el kernel "dobla"
#    el espacio para que sí se pueda. El resultado es una frontera CURVA.
#      kernel="linear" -> carretera recta
#      kernel="rbf"    -> carretera curva (la más usada)
#
#  ★ LO ESPECIAL:
#    - Mide distancias, así que ESCALAR es OBLIGATORIO.
#    - Ajustes clave: kernel y C.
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
from sklearn.svm import SVC                       # clasificador SVM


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
#  PASO 3 · SEPARAR Y ESCALAR             ★ OBLIGATORIO EN SVM
# ==============================================================================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)  # 75 % / 25 %
escalador = StandardScaler()                      # creamos el escalador
X_train = escalador.fit_transform(X_train)        # aprende y aplica la escala
X_test = escalador.transform(X_test)              # aplica la misma escala a prueba


# ==============================================================================
#  PASO 4 · CREAR EL MODELO               ★ ESPECÍFICO DE ESTE MODELO
#  kernel = forma de la frontera ("linear" recta, "rbf" curva)
#  C      = cuánto castiga los errores.
#           C pequeño -> carretera ancha, permite algún fallo (más prudente)
#           C grande  -> carretera estrecha, intenta no fallar ninguno
# ==============================================================================
modelo = SVC(kernel="rbf", C=1.0)                 # SVM con frontera curva


# ==============================================================================
#  PASO 5 · ENTRENAR
# ==============================================================================
modelo.fit(X_train, y_train)                      # busca la carretera más ancha
print(f"De {len(X_train)} puntos, solo {len(modelo.support_)} son 'vectores de soporte'")  # support_ = posiciones de los vectores de soporte
print("   (los únicos que importan para dibujar la frontera)")  # aclaración


# ==============================================================================
#  PASO 6 · PREDECIR
# ==============================================================================
predicciones = modelo.predict(X_test)             # predicción para los datos de prueba
caso = escalador.transform([[45, 30]])            # planta con 45 % de humedad y 30°, escalada
distancia = modelo.decision_function(caso)[0]   # ★ positivo = REGAR, negativo = NO REGAR
decision = "REGAR" if distancia > 0 else "NO REGAR"  # traducimos el signo a texto
print(f"\nPlanta con humedad 45%, 30°: {decision}")  # decisión
print(f"   (distancia a la frontera: {distancia:+.2f}; cuanto más lejos de 0, más seguro)")  # +.2f muestra el signo


# ==============================================================================
#  PASO 7 · EVALUAR (y comparar kernel recto vs curvo)
# ==============================================================================
acierto = accuracy_score(y_test, predicciones)    # acierto del kernel rbf
lineal = SVC(kernel="linear").fit(X_train, y_train)  # SVM con frontera recta, para comparar
acierto_lineal = accuracy_score(y_test, lineal.predict(X_test))  # su acierto
print(f"\nKernel 'linear' (recta): {acierto_lineal * 100:.1f}%")  # en %
print(f"Kernel 'rbf'    (curva): {acierto * 100:.1f}%")  # en %


# ==============================================================================
#  PASO 8 · VISUALIZAR: kernel lineal vs rbf
#  Los puntos con círculo negro son los vectores de soporte.
# ==============================================================================
xx, yy = np.meshgrid(np.linspace(0, 100, 200), np.linspace(10, 40, 200))  # rejilla 200x200
rejilla = escalador.transform(np.column_stack([xx.ravel(), yy.ravel()]))  # aplanada y escalada
X_train_original = escalador.inverse_transform(X_train)  # datos de entrenamiento sin escalar (para dibujarlos en % y °C)

fig, ejes = plt.subplots(1, 2, figsize=(14, 5))   # dos gráficos lado a lado
for ax, m, nombre, nota in [(ejes[0], lineal, "linear (recta)", acierto_lineal),  # izquierda: kernel lineal
                            (ejes[1], modelo, "rbf (curva)", acierto)]:           # derecha: kernel rbf
    zz = m.decision_function(rejilla).reshape(xx.shape)  # distancia a la frontera en cada punto
    ax.contourf(xx, yy, zz > 0, cmap="RdYlBu_r", alpha=0.3)  # colorea: rojo donde > 0 (REGAR), azul donde < 0
    ax.contour(xx, yy, zz, levels=[-1, 0, 1], colors="k", linestyles=["--", "-", "--"])  # frontera (0) y bordes de la carretera (-1 y +1)
    ax.scatter(humedad, temperatura, c=y, cmap="RdYlBu_r", s=12)  # datos reales
    sv = X_train_original[m.support_]             # coordenadas de los vectores de soporte
    ax.scatter(sv[:, 0], sv[:, 1], facecolors="none", edgecolors="k", s=50, linewidths=0.8)  # círculos negros vacíos alrededor
    ax.set_title(f"SVM kernel {nombre} · acierto {nota * 100:.0f}%")  # título
    ax.set_xlabel("Humedad (%)")                  # eje horizontal
ejes[0].set_ylabel("Temperatura (°C)")            # eje vertical en el primero
plt.suptitle("Línea continua = frontera · líneas discontinuas = bordes de la 'carretera'")  # título general
plt.tight_layout()                                # ajusta márgenes


# ==============================================================================
#  EXPLICACIÓN DEL GRÁFICO EN UN .TXT  (se crea y se abre al ejecutar)
# ==============================================================================
explicacion = f"""EXPLICACIÓN DEL GRÁFICO · 12 SVM (MÁQUINA DE SOPORTE VECTORIAL)
==============================================================

La ventana tiene DOS gráficos: SVM con kernel LINEAL (izquierda) y con kernel RBF (derecha).

EN CADA GRÁFICO
- Eje horizontal: humedad del suelo (%).   Eje vertical: temperatura (°C).
- PUNTOS de color: las mediciones reales. ROJO = había que REGAR, AZUL = NO regar.
- FONDO: la decisión del modelo. Zona roja = REGAR, zona azul = NO REGAR.
- LÍNEA NEGRA CONTINUA: la FRONTERA de decisión.
- LÍNEAS NEGRAS DISCONTINUAS: los dos bordes de la "carretera" (el margen). SVM intenta
  que esta carretera sea lo más ancha posible sin que haya puntos dentro.
- PUNTOS RODEADOS CON UN CÍRCULO NEGRO: los "vectores de soporte". Son los puntos que
  tocan o invaden la carretera. Solo ellos deciden dónde va la frontera; el resto de
  puntos podrían borrarse y la frontera sería la misma.

COMPARACIÓN
- Kernel LINEAL: la frontera es una RECTA. No puede seguir la "montaña" de los datos,
  así que falla más. Acierto: {acierto_lineal * 100:.1f} %.
- Kernel RBF: "dobla" el espacio y la frontera sale CURVA, siguiendo la forma real.
  Acierto: {acierto * 100:.1f} %.

RESULTADOS DE ESTA EJECUCIÓN
- Vectores de soporte del modelo RBF: {len(modelo.support_)} de {len(X_train)} puntos de entrenamiento.
"""                                               # texto con la explicación
ruta_txt = os.path.splitext(os.path.abspath(__file__))[0] + "_explicacion.txt"  # misma carpeta y nombre que este .py + _explicacion.txt
with open(ruta_txt, "w", encoding="utf-8") as archivo:  # crea el .txt
    archivo.write(explicacion)                    # escribe la explicación
print(f"\nExplicación del gráfico guardada en: {ruta_txt}")  # avisamos de dónde está
os.startfile(ruta_txt)                            # abre el .txt en el Bloc de notas (Windows)

plt.show()                                        # muestra el gráfico
