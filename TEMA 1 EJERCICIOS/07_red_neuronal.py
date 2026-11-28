# ==============================================================================
#  EJEMPLO 7 · RED NEURONAL (MLP)
#  Familia: REDES NEURONALES / DEEP LEARNING
# ------------------------------------------------------------------------------
#  ¿QUÉ HACE?
#    Reconoce NÚMEROS ESCRITOS A MANO (del 0 al 9) en imágenes pequeñas
#    de 8x8 píxeles.
#
#  ¿CÓMO APRENDE?
#    Imita (muy simplificado) al cerebro: muchas "neuronas" en CAPAS.
#
#        ENTRADA            CAPA OCULTA          SALIDA
#      (64 píxeles)  ->  (64 neuronas)  ->  (10 neuronas: 0,1,2...9)
#
#    Cada neurona suma lo que le llega, multiplicado por unos "pesos".
#    Entrenar = ir ajustando esos pesos poco a poco para equivocarse menos.
#
#  IDEA PARA TONTITOS:
#    Es como un equipo en cadena: los primeros ven píxeles sueltos, los del
#    medio ven trazos ("una raya", "un círculo") y los últimos deciden
#    "¡esto es un 8!".
#
#  ★ DIFERENCIA CON LOS DEMÁS:
#    - Sirve para cosas difíciles: imágenes, sonido, texto.
#    - Necesita ESCALAR los datos y entrena por "vueltas" (iteraciones).
#    - Hay que elegir cuántas capas y neuronas tiene (su "arquitectura").
#    - Para redes grandes de verdad se usa PyTorch o TensorFlow; para
#      empezar, scikit-learn tiene esta versión sencilla.
# ==============================================================================


# ==============================================================================
#  PASO 1 · IMPORTAR LIBRERÍAS
# ==============================================================================
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits              # imágenes de números
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix

# ★ ESPECÍFICO: las redes neuronales necesitan datos escalados
from sklearn.preprocessing import StandardScaler

# ★ ESPECÍFICO DE ESTE MODELO
from sklearn.neural_network import MLPClassifier


# ==============================================================================
#  PASO 2 · CONSEGUIR LOS DATOS
#  1.797 imágenes de 8x8 píxeles. Cada píxel es un número de 0 (blanco)
#  a 16 (negro). Aplanamos cada imagen en una fila de 64 números.
# ==============================================================================
digitos = load_digits()
X = digitos.data            # 1797 filas x 64 columnas (los píxeles)
y = digitos.target          # el número que es (0 a 9)

print(f"Tenemos {X.shape[0]} imágenes de {X.shape[1]} píxeles cada una")
print(f"\nAsí 've' el ordenador la primera imagen (es un {y[0]}):")
for fila in digitos.images[0].astype(int):
    print("   " + " ".join(f"{p:2d}" for p in fila))


# ==============================================================================
#  PASO 3 · SEPARAR Y ESCALAR             ★ ESPECÍFICO: escalar es obligatorio
#  OJO: el escalador se ajusta SOLO con los datos de entrenamiento
#  (.fit_transform) y luego se aplica igual a los de prueba (.transform).
# ==============================================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

escalador = StandardScaler()
X_train = escalador.fit_transform(X_train)
X_test = escalador.transform(X_test)


# ==============================================================================
#  PASO 4 · CREAR EL MODELO               ★ ESPECÍFICO DE ESTE MODELO
#  hidden_layer_sizes = (64,)    -> 1 capa oculta con 64 neuronas
#                       (64, 32) -> 2 capas: 64 y luego 32 neuronas
#  max_iter           = cuántas vueltas de entrenamiento como máximo
#  activation="relu"  = cómo "se enciende" cada neurona (la más usada)
# ==============================================================================
modelo = MLPClassifier(
    hidden_layer_sizes=(64,),
    activation="relu",
    max_iter=300,
    random_state=42,
)


# ==============================================================================
#  PASO 5 · ENTRENAR
#  Aquí es donde ajusta los miles de pesos. Puede tardar unos segundos.
# ==============================================================================
print("\nEntrenando la red neuronal...")
modelo.fit(X_train, y_train)
print(f"Terminado en {modelo.n_iter_} vueltas")

# ★ ESPECÍFICO: cuántos "pesos" ha tenido que aprender
total_pesos = sum(p.size for p in modelo.coefs_) + sum(b.size for b in modelo.intercepts_)
print(f"La red tiene {total_pesos:,} pesos ajustados")


# ==============================================================================
#  PASO 6 · PREDECIR
# ==============================================================================
predicciones = modelo.predict(X_test)

# ★ ESPECÍFICO: también nos dice CÓMO DE SEGURA está (probabilidad)
probabilidades = modelo.predict_proba(X_test[:1])[0]
print(f"\nPrimera imagen de prueba: la red dice que es un {predicciones[0]} "
      f"(segura al {probabilidades.max() * 100:.1f}%). Era un {y_test[0]}.")


# ==============================================================================
#  PASO 7 · EVALUAR
# ==============================================================================
acierto = accuracy_score(y_test, predicciones)
print(f"\nAcierta el {acierto * 100:.1f}% de las imágenes que nunca había visto")

print("\nMatriz de confusión (filas = número real, columnas = lo que dijo):")
print(confusion_matrix(y_test, predicciones))


# ==============================================================================
#  PASO 8 · VISUALIZAR
#  Arriba: algunas imágenes con lo que dice la red (verde = bien, rojo = mal)
#  Abajo: la curva de error bajando mientras aprende
# ==============================================================================
fig = plt.figure(figsize=(12, 7))

# Volvemos a las imágenes originales (sin escalar) para dibujarlas
imagenes_test = escalador.inverse_transform(X_test).reshape(-1, 8, 8)
for i in range(10):
    ax = fig.add_subplot(2, 10, i + 1)
    ax.imshow(imagenes_test[i], cmap="gray_r")
    color = "green" if predicciones[i] == y_test[i] else "red"
    ax.set_title(f"Dice: {predicciones[i]}", color=color, fontsize=10)
    ax.axis("off")

ax = fig.add_subplot(2, 1, 2)
ax.plot(modelo.loss_curve_, color="purple", linewidth=2)
ax.set_title("Curva de aprendizaje: el error baja en cada vuelta")
ax.set_xlabel("Vuelta (iteración)")
ax.set_ylabel("Error (loss)")
ax.grid(alpha=0.3)

plt.tight_layout()
plt.show()
