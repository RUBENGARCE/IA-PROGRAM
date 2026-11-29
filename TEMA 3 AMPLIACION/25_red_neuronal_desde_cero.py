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
import numpy as np
import matplotlib.pyplot as plt


# ==============================================================================
#  PASO 2 · CONSEGUIR LOS DATOS: la tabla XOR
# ==============================================================================
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
y = np.array([[0], [1], [1], [0]], dtype=float)


# ==============================================================================
#  PASO 3 · PREPARAR: funciones de activación
#  La sigmoide "aplasta" cualquier número a un valor entre 0 y 1.
# ==============================================================================
def sigmoide(z):
    return 1 / (1 + np.exp(-z))

def derivada_sigmoide(s):          # s = sigmoide(z) ya calculada
    return s * (1 - s)


# ==============================================================================
#  PASO 4 · CREAR LA RED            ★ ESPECÍFICO
#     2 entradas  ->  4 neuronas ocultas  ->  1 salida
#  Los pesos empiezan AL AZAR (si empezaran todos iguales, aprenderían lo mismo).
# ==============================================================================
rng = np.random.default_rng(1)
neuronas_ocultas = 4            # ★ prueba 1, 2, 4 u 8
W1 = rng.normal(0, 1, (2, neuronas_ocultas))   # pesos entrada -> oculta
b1 = np.zeros((1, neuronas_ocultas))
W2 = rng.normal(0, 1, (neuronas_ocultas, 1))   # pesos oculta -> salida
b2 = np.zeros((1, 1))
learning_rate = 1.0             # ★
epocas = 5000

print(f"La red tiene {W1.size + b1.size + W2.size + b2.size} números (pesos) que ajustar")


# ==============================================================================
#  PASO 5 · ENTRENAR: forward + backpropagation
# ==============================================================================
perdidas = []
for epoca in range(epocas):
    # --- FORWARD ---
    oculta = sigmoide(X @ W1 + b1)          # lo que "ven" las neuronas ocultas
    salida = sigmoide(oculta @ W2 + b2)     # la respuesta de la red (0..1)

    # --- ERROR ---
    perdida = np.mean((salida - y) ** 2)
    perdidas.append(perdida)

    # --- BACKPROPAGATION (regla de la cadena) ---
    d_salida = (salida - y) * derivada_sigmoide(salida)        # culpa de la salida
    d_oculta = (d_salida @ W2.T) * derivada_sigmoide(oculta)   # culpa de cada oculta

    # --- ACTUALIZAR PESOS (descenso de gradiente) ---
    W2 -= learning_rate * oculta.T @ d_salida
    b2 -= learning_rate * d_salida.sum(axis=0, keepdims=True)
    W1 -= learning_rate * X.T @ d_oculta
    b1 -= learning_rate * d_oculta.sum(axis=0, keepdims=True)

    if epoca % 1000 == 0:
        print(f"Época {epoca:5d}  ->  error {perdida:.4f}")


# ==============================================================================
#  PASO 6 · PREDECIR
# ==============================================================================
def predecir(entradas):
    return sigmoide(sigmoide(entradas @ W1 + b1) @ W2 + b2)

print("\nResultado final:")
for fila, real in zip(X, y):
    p = predecir(fila.reshape(1, -1))[0, 0]
    print(f"   A={int(fila[0])} B={int(fila[1])}  ->  la red dice {p:.3f}  "
          f"(redondeado {int(p > 0.5)})   correcto: {int(real[0])}")


# ==============================================================================
#  PASO 7 · EVALUAR
# ==============================================================================
aciertos = np.sum((predecir(X) > 0.5) == y)
print(f"\nAcierta {aciertos} de 4")

# Comparación: un modelo LINEAL no puede con XOR
from sklearn.linear_model import LogisticRegression
lineal = LogisticRegression().fit(X, y.ravel())
print(f"Una regresión logística (solo rectas) acierta {np.sum(lineal.predict(X) == y.ravel())} de 4")


# ==============================================================================
#  PASO 8 · VISUALIZAR
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

ax1.plot(perdidas)
ax1.set_title("Curva de pérdida: el error baja al entrenar")
ax1.set_xlabel("época")
ax1.set_ylabel("error")

xx, yy = np.meshgrid(np.linspace(-0.5, 1.5, 200), np.linspace(-0.5, 1.5, 200))
zz = predecir(np.column_stack([xx.ravel(), yy.ravel()])).reshape(xx.shape)
ax2.contourf(xx, yy, zz, levels=20, cmap="RdYlBu_r", alpha=0.7)
ax2.scatter(X[:, 0], X[:, 1], c=y.ravel(), cmap="RdYlBu_r", edgecolors="k", s=200)
ax2.set_title("Frontera aprendida: ¡no es una recta!")
ax2.set_xlabel("interruptor A")
ax2.set_ylabel("interruptor B")

plt.tight_layout()
plt.show()
