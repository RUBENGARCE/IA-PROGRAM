# ==============================================================================
#  EJEMPLO 25 · RED NEURONAL DESDE CERO (solo numpy)
#  Familia: REDES NEURONALES -> por dentro
# ------------------------------------------------------------------------------
#  ¿QUÉ HACE?
#    Construye una red neuronal pequeñita a mano y la entrena para resolver
#    el problema XOR: "enciende la luz si UNO de los dos interruptores está
#    encendido, pero NO si lo están los dos".
#
#        interruptor A | interruptor B | luz
#              0       |       0       |  0
#              0       |       1       |  1
#              1       |       0       |  1
#              1       |       1       |  0
#
#    Una recta NO puede separar esto (prueba a dibujarlo). Hace falta una
#    capa oculta: por eso XOR es el "hola mundo" de las redes neuronales.
#
#  ¿CÓMO APRENDE?
#    1. FORWARD (hacia delante): los datos pasan capa a capa hasta la salida.
#    2. ERROR: se compara la salida con la respuesta correcta.
#    3. BACKPROPAGATION (hacia atrás): se reparte la culpa del error entre
#       todos los pesos, de la salida hacia la entrada.
#    4. Cada peso se mueve un poquito para equivocarse menos (descenso de
#       gradiente, ejemplo 24).
#
#  IDEA PARA TONTITOS:
#    Un equipo de fútbol que pierde. El entrenador ve el resultado (error) y
#    va hacia atrás: "el portero tuvo un 30 % de culpa, la defensa un 50 %…".
#    Cada uno corrige SU parte. Tras muchos partidos, el equipo gana.
#
#  ★ LO ESPECIAL:
#    - Función de activación (sigmoide): sin ella la red solo haría rectas.
#    - Es EXACTAMENTE lo que hace MLPClassifier (ejemplo 07), pero a la vista.
# ==============================================================================


# ==============================================================================
#  PASO 1 · IMPORTAR LIBRERÍAS
# ==============================================================================
import os                                       # para crear y abrir el .txt con la explicación del gráfico
import numpy as np                              # cálculos con números y matrices
import matplotlib.pyplot as plt                 # gráficos


# ==============================================================================
#  PASO 2 · CONSEGUIR LOS DATOS: la tabla XOR
# ==============================================================================
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)  # las 4 combinaciones de interruptores (4 filas x 2 columnas)
y = np.array([[0], [1], [1], [0]], dtype=float)  # la luz correcta para cada combinación (4 filas x 1 columna)


# ==============================================================================
#  PASO 3 · PREPARAR: funciones de activación
#  La sigmoide "aplasta" cualquier número a un valor entre 0 y 1.
# ==============================================================================
def sigmoide(z):                                # función sigmoide
    return 1 / (1 + np.exp(-z))                 # números muy negativos -> casi 0; muy positivos -> casi 1

def derivada_sigmoide(s):          # s = sigmoide(z) ya calculada
    return s * (1 - s)                          # pendiente de la sigmoide (la necesita backpropagation)


# ==============================================================================
#  PASO 4 · CREAR LA RED            ★ ESPECÍFICO
#     2 entradas  ->  4 neuronas ocultas  ->  1 salida
#  Los pesos empiezan AL AZAR (si empezaran todos iguales, aprenderían lo mismo).
# ==============================================================================
rng = np.random.default_rng(1)                  # generador de números aleatorios con semilla 1
neuronas_ocultas = 4            # ★ prueba 1, 2, 4 u 8
W1 = rng.normal(0, 1, (2, neuronas_ocultas))   # pesos entrada -> oculta
b1 = np.zeros((1, neuronas_ocultas))           # sesgos de la capa oculta (empiezan en 0)
W2 = rng.normal(0, 1, (neuronas_ocultas, 1))   # pesos oculta -> salida
b2 = np.zeros((1, 1))                          # sesgo de la neurona de salida
learning_rate = 1.0             # ★ tamaño del paso
epocas = 5000                   # número de vueltas de entrenamiento

print(f"La red tiene {W1.size + b1.size + W2.size + b2.size} números (pesos) que ajustar")  # .size = cuántos números tiene cada matriz


# ==============================================================================
#  PASO 5 · ENTRENAR: forward + backpropagation
# ==============================================================================
perdidas = []                                   # error en cada época
for epoca in range(epocas):                     # 5000 vueltas
    # --- FORWARD ---
    oculta = sigmoide(X @ W1 + b1)          # lo que "ven" las neuronas ocultas ("@" = multiplicación de matrices)
    salida = sigmoide(oculta @ W2 + b2)     # la respuesta de la red (0..1)

    # --- ERROR ---
    perdida = np.mean((salida - y) ** 2)        # error cuadrático medio
    perdidas.append(perdida)                    # lo guardamos para la curva

    # --- BACKPROPAGATION (regla de la cadena) ---
    d_salida = (salida - y) * derivada_sigmoide(salida)        # culpa de la salida
    d_oculta = (d_salida @ W2.T) * derivada_sigmoide(oculta)   # culpa de cada oculta (W2.T = W2 traspuesta)

    # --- ACTUALIZAR PESOS (descenso de gradiente) ---
    W2 -= learning_rate * oculta.T @ d_salida   # corrige los pesos oculta -> salida
    b2 -= learning_rate * d_salida.sum(axis=0, keepdims=True)  # corrige el sesgo de salida
    W1 -= learning_rate * X.T @ d_oculta        # corrige los pesos entrada -> oculta
    b1 -= learning_rate * d_oculta.sum(axis=0, keepdims=True)  # corrige los sesgos ocultos

    if epoca % 1000 == 0:                       # cada 1000 épocas...
        print(f"Época {epoca:5d}  ->  error {perdida:.4f}")  # ...mostramos el error


# ==============================================================================
#  PASO 6 · PREDECIR
# ==============================================================================
def predecir(entradas):                         # pasa unas entradas por la red ya entrenada
    return sigmoide(sigmoide(entradas @ W1 + b1) @ W2 + b2)  # forward completo en una línea

print("\nResultado final:")                     # título
for fila, real in zip(X, y):                    # recorremos las 4 combinaciones
    p = predecir(fila.reshape(1, -1))[0, 0]     # la convertimos en tabla de 1 fila y sacamos el número
    print(f"   A={int(fila[0])} B={int(fila[1])}  ->  la red dice {p:.3f}  "
          f"(redondeado {int(p > 0.5)})   correcto: {int(real[0])}")  # mostramos predicción y respuesta correcta


# ==============================================================================
#  PASO 7 · EVALUAR
# ==============================================================================
aciertos = np.sum((predecir(X) > 0.5) == y)     # cuántas de las 4 acierta (redondeando a 0/1)
print(f"\nAcierta {aciertos} de 4")              # resultado

# Comparación: un modelo LINEAL no puede con XOR
from sklearn.linear_model import LogisticRegression  # importamos aquí solo para comparar
lineal = LogisticRegression().fit(X, y.ravel())  # regresión logística (solo hace fronteras rectas)
aciertos_lineal = np.sum(lineal.predict(X) == y.ravel())  # sus aciertos
print(f"Una regresión logística (solo rectas) acierta {aciertos_lineal} de 4")  # resultado


# ==============================================================================
#  PASO 8 · VISUALIZAR
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))  # dos gráficos lado a lado

ax1.plot(perdidas)                              # curva del error
ax1.set_title("Curva de pérdida: el error baja al entrenar")  # título
ax1.set_xlabel("época")                         # eje horizontal
ax1.set_ylabel("error")                         # eje vertical

xx, yy = np.meshgrid(np.linspace(-0.5, 1.5, 200), np.linspace(-0.5, 1.5, 200))  # rejilla 200x200 alrededor de los 4 puntos
zz = predecir(np.column_stack([xx.ravel(), yy.ravel()])).reshape(xx.shape)  # salida de la red en cada punto
ax2.contourf(xx, yy, zz, levels=20, cmap="RdYlBu_r", alpha=0.7)  # fondo coloreado según la salida
ax2.scatter(X[:, 0], X[:, 1], c=y.ravel(), cmap="RdYlBu_r", edgecolors="k", s=200)  # los 4 puntos de la tabla XOR, grandes
ax2.set_title("Frontera aprendida: ¡no es una recta!")  # título
ax2.set_xlabel("interruptor A")                 # eje horizontal
ax2.set_ylabel("interruptor B")                 # eje vertical

plt.tight_layout()                              # ajusta márgenes


# ==============================================================================
#  EXPLICACIÓN DEL GRÁFICO EN UN .TXT  (se crea y se abre al ejecutar)
# ==============================================================================
explicacion = f"""EXPLICACIÓN DEL GRÁFICO · 25 RED NEURONAL DESDE CERO (XOR)
=========================================================

La ventana tiene DOS gráficos.

GRÁFICO IZQUIERDO: CURVA DE PÉRDIDA
- Eje horizontal: la época (vuelta de entrenamiento), de 0 a {epocas}.
- Eje vertical: el error de la red.
- Al principio el error está alto (los pesos son aleatorios). Puede quedarse un rato
  "atascado" casi plano y de repente caer en picado: es el momento en que la red
  "entiende" el truco del XOR. Al final se queda cerca de 0.

GRÁFICO DERECHO: FRONTERA APRENDIDA
- Eje horizontal: el interruptor A (0 = apagado, 1 = encendido).
- Eje vertical: el interruptor B.
- Los 4 PUNTOS GRANDES son las 4 combinaciones de la tabla XOR:
    abajo-izquierda (0,0) y arriba-derecha (1,1) -> AZUL  = luz APAGADA
    arriba-izquierda (0,1) y abajo-derecha (1,0) -> ROJO  = luz ENCENDIDA
- FONDO: lo que respondería la red en cada punto del plano.
    Rojo = encendería la luz.  Azul = la apagaría.  Amarillo = duda.
- Fíjate en que la zona roja es una FRANJA en diagonal (o dos zonas separadas), NO un
  lado de una recta. Con una sola línea recta es imposible dejar los dos rojos a un lado
  y los dos azules al otro. La capa oculta es lo que permite doblar la frontera.

RESULTADOS DE ESTA EJECUCIÓN
- Red neuronal ({neuronas_ocultas} neuronas ocultas): acierta {aciertos} de 4.
- Regresión logística (solo rectas): acierta {aciertos_lineal} de 4.
- Error final de la red: {perdidas[-1]:.4f}
"""                                             # texto con la explicación
ruta_txt = os.path.splitext(os.path.abspath(__file__))[0] + "_explicacion.txt"  # misma carpeta y nombre que este .py + _explicacion.txt
with open(ruta_txt, "w", encoding="utf-8") as archivo:  # crea el .txt
    archivo.write(explicacion)                  # escribe la explicación
print(f"\nExplicación del gráfico guardada en: {ruta_txt}")  # avisamos de dónde está
os.startfile(ruta_txt)                          # abre el .txt en el Bloc de notas (Windows)

plt.show()                                      # muestra el gráfico
