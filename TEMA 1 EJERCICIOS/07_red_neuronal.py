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
import os                                             # para crear y abrir el .txt con la explicación del gráfico
import numpy as np                                    # cálculos con números
import matplotlib.pyplot as plt                       # gráficos
from sklearn.datasets import load_digits              # imágenes de números escritos a mano
from sklearn.model_selection import train_test_split  # separar entrenamiento y prueba
from sklearn.metrics import accuracy_score, confusion_matrix  # % de aciertos y tabla de errores

# ★ ESPECÍFICO: las redes neuronales necesitan datos escalados
from sklearn.preprocessing import StandardScaler      # escalador

# ★ ESPECÍFICO DE ESTE MODELO
from sklearn.neural_network import MLPClassifier      # red neuronal para clasificar


# ==============================================================================
#  PASO 2 · CONSEGUIR LOS DATOS
#  1.797 imágenes de 8x8 píxeles. Cada píxel es un número de 0 (blanco)
#  a 16 (negro). Aplanamos cada imagen en una fila de 64 números.
# ==============================================================================
digitos = load_digits()                               # carga las imágenes
X = digitos.data            # 1797 filas x 64 columnas (los píxeles)
y = digitos.target          # el número que es (0 a 9)

print(f"Tenemos {X.shape[0]} imágenes de {X.shape[1]} píxeles cada una")  # tamaño de los datos
print(f"\nAsí 've' el ordenador la primera imagen (es un {y[0]}):")       # título
for fila in digitos.images[0].astype(int):            # recorre las 8 filas de la primera imagen (como enteros)
    print("   " + " ".join(f"{p:2d}" for p in fila))  # imprime los 8 píxeles de la fila separados por espacios


# ==============================================================================
#  PASO 3 · SEPARAR Y ESCALAR             ★ ESPECÍFICO: escalar es obligatorio
#  OJO: el escalador se ajusta SOLO con los datos de entrenamiento
#  (.fit_transform) y luego se aplica igual a los de prueba (.transform).
# ==============================================================================
X_train, X_test, y_train, y_test = train_test_split(  # reparte los datos
    X, y, test_size=0.2, random_state=42              # 80 % / 20 %
)                                                     # fin de la llamada

escalador = StandardScaler()                          # creamos el escalador
X_train = escalador.fit_transform(X_train)            # aprende la escala con entrenamiento y la aplica
X_test = escalador.transform(X_test)                  # aplica la MISMA escala a prueba (sin volver a aprender)


# ==============================================================================
#  PASO 4 · CREAR EL MODELO               ★ ESPECÍFICO DE ESTE MODELO
#  hidden_layer_sizes = (64,)    -> 1 capa oculta con 64 neuronas
#                       (64, 32) -> 2 capas: 64 y luego 32 neuronas
#  max_iter           = cuántas vueltas de entrenamiento como máximo
#  activation="relu"  = cómo "se enciende" cada neurona (la más usada)
# ==============================================================================
modelo = MLPClassifier(                               # creamos la red
    hidden_layer_sizes=(64,),                         # 1 capa oculta de 64 neuronas
    activation="relu",                                # función de activación ReLU
    max_iter=300,                                     # como mucho 300 vueltas
    random_state=42,                                  # pesos iniciales siempre iguales
)                                                     # fin de la llamada


# ==============================================================================
#  PASO 5 · ENTRENAR
#  Aquí es donde ajusta los miles de pesos. Puede tardar unos segundos.
# ==============================================================================
print("\nEntrenando la red neuronal...")              # aviso
modelo.fit(X_train, y_train)                          # entrena la red
print(f"Terminado en {modelo.n_iter_} vueltas")       # cuántas vueltas necesitó

# ★ ESPECÍFICO: cuántos "pesos" ha tenido que aprender
total_pesos = sum(p.size for p in modelo.coefs_) + sum(b.size for b in modelo.intercepts_)  # pesos de las conexiones + "sesgos" de cada neurona
print(f"La red tiene {total_pesos:,} pesos ajustados")  # lo mostramos con separador de miles


# ==============================================================================
#  PASO 6 · PREDECIR
# ==============================================================================
predicciones = modelo.predict(X_test)                 # número que cree que es cada imagen de prueba

# ★ ESPECÍFICO: también nos dice CÓMO DE SEGURA está (probabilidad)
probabilidades = modelo.predict_proba(X_test[:1])[0]  # probabilidad de cada número (0-9) para la primera imagen
print(f"\nPrimera imagen de prueba: la red dice que es un {predicciones[0]} "
      f"(segura al {probabilidades.max() * 100:.1f}%). Era un {y_test[0]}.")  # la probabilidad más alta es su seguridad


# ==============================================================================
#  PASO 7 · EVALUAR
# ==============================================================================
acierto = accuracy_score(y_test, predicciones)        # proporción de aciertos
print(f"\nAcierta el {acierto * 100:.1f}% de las imágenes que nunca había visto")  # en %

print("\nMatriz de confusión (filas = número real, columnas = lo que dijo):")  # título
print(confusion_matrix(y_test, predicciones))         # tabla 10 x 10


# ==============================================================================
#  PASO 8 · VISUALIZAR
#  Arriba: algunas imágenes con lo que dice la red (verde = bien, rojo = mal)
#  Abajo: la curva de error bajando mientras aprende
# ==============================================================================
fig = plt.figure(figsize=(12, 7))                     # ventana de 12 x 7

# Volvemos a las imágenes originales (sin escalar) para dibujarlas
imagenes_test = escalador.inverse_transform(X_test).reshape(-1, 8, 8)  # deshace la escala y vuelve a formar imágenes de 8x8
for i in range(10):                                   # las 10 primeras imágenes de prueba
    ax = fig.add_subplot(2, 10, i + 1)                # cuadrícula de 2 filas x 10 columnas; posición i+1 (fila de arriba)
    ax.imshow(imagenes_test[i], cmap="gray_r")        # dibuja la imagen en escala de grises (gray_r = blanco de fondo)
    color = "green" if predicciones[i] == y_test[i] else "red"  # verde si acierta, rojo si falla
    ax.set_title(f"Dice: {predicciones[i]}", color=color, fontsize=10)  # título con la predicción
    ax.axis("off")                                    # quita los ejes (no hacen falta en una imagen)

ax = fig.add_subplot(2, 1, 2)                         # cuadrícula de 2 filas x 1 columna; posición 2 (toda la fila de abajo)
ax.plot(modelo.loss_curve_, color="purple", linewidth=2)  # error en cada vuelta de entrenamiento
ax.set_title("Curva de aprendizaje: el error baja en cada vuelta")  # título
ax.set_xlabel("Vuelta (iteración)")                   # eje horizontal
ax.set_ylabel("Error (loss)")                         # eje vertical
ax.grid(alpha=0.3)                                    # cuadrícula

plt.tight_layout()                                    # ajusta márgenes


# ==============================================================================
#  EXPLICACIÓN DEL GRÁFICO EN UN .TXT  (se crea y se abre al ejecutar)
# ==============================================================================
aciertos_10 = int(np.sum(predicciones[:10] == y_test[:10]))  # cuántas de las 10 imágenes dibujadas acierta
explicacion = f"""EXPLICACIÓN DEL GRÁFICO · 07 RED NEURONAL (MLP)
===============================================

La ventana tiene DOS partes.

PARTE DE ARRIBA: 10 IMÁGENES DE PRUEBA
- Son 10 números escritos a mano que la red NUNCA vio al entrenar.
- Cada imagen es de solo 8x8 píxeles, por eso se ven "pixeladas".
- Encima de cada una pone "Dice: X", que es el número que cree la red.
    VERDE = ha acertado.
    ROJO  = se ha equivocado.
- En esta ejecución acierta {aciertos_10} de estas 10.

PARTE DE ABAJO: CURVA DE APRENDIZAJE
- Eje horizontal: las vueltas (iteraciones) de entrenamiento. En cada vuelta la red
  ve todas las imágenes de entrenamiento y ajusta sus pesos un poco.
- Eje vertical: el error ("loss"). Cuanto más bajo, mejor.
- La curva baja MUY rápido al principio (aprende lo fácil) y luego se aplana
  (ya solo afina detalles). Cuando casi no baja, el entrenamiento se detiene.

RESULTADOS DE ESTA EJECUCIÓN
- Vueltas de entrenamiento: {modelo.n_iter_}
- Pesos ajustados por la red: {total_pesos:,}
- Acierto con imágenes nuevas: {acierto * 100:.1f} %
"""                                                   # texto con la explicación
ruta_txt = os.path.splitext(os.path.abspath(__file__))[0] + "_explicacion.txt"  # misma carpeta y nombre que este .py + _explicacion.txt
with open(ruta_txt, "w", encoding="utf-8") as archivo:  # crea el .txt
    archivo.write(explicacion)                        # escribe la explicación
print(f"\nExplicación del gráfico guardada en: {ruta_txt}")  # avisamos de dónde está
os.startfile(ruta_txt)                                # abre el .txt en el Bloc de notas (Windows)

plt.show()                                            # muestra el gráfico
