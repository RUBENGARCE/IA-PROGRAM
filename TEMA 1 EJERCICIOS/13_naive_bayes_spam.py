# ==============================================================================
#  EJEMPLO 13 · NAIVE BAYES (DETECTOR DE SPAM)
#  Familia: APRENDIZAJE SUPERVISADO -> CLASIFICACIÓN DE TEXTO
# ------------------------------------------------------------------------------
#  ¿QUÉ HACE?
#    Lee un mensaje y dice si es SPAM o NORMAL.
#
#  ¿CÓMO APRENDE?
#    Cuenta cuántas veces sale cada palabra en los mensajes spam y en los
#    normales. Luego, para un mensaje nuevo, calcula probabilidades:
#       "GRATIS" sale mucho en spam      -> sube la probabilidad de spam
#       "reunión" sale mucho en normales -> baja la probabilidad de spam
#
#  ¿POR QUÉ "NAIVE" (INGENUO)?
#    Porque supone que cada palabra es independiente de las demás
#    (no entiende frases, solo cuenta palabras). Aun así funciona muy bien.
#
#  ★ LO ESPECIAL:
#    - Trabaja con TEXTO. Primero hay que convertir el texto en números
#      con CountVectorizer (cuenta palabras).
#    - Es rapidísimo y necesita pocos ejemplos.
# ==============================================================================


# ==============================================================================
#  PASO 1 · IMPORTAR LIBRERÍAS
# ==============================================================================
import os                                         # para crear y abrir el .txt con la explicación del gráfico
import numpy as np                                # cálculos con números
import matplotlib.pyplot as plt                   # gráficos
from sklearn.model_selection import train_test_split  # separar entrenamiento y prueba
from sklearn.metrics import accuracy_score, confusion_matrix  # % de aciertos y tabla de errores

# ★ ESPECÍFICO: convertir texto en números
from sklearn.feature_extraction.text import CountVectorizer  # cuenta palabras

# ★ ESPECÍFICO DE ESTE MODELO
from sklearn.naive_bayes import MultinomialNB     # Naive Bayes para recuentos de palabras


# ==============================================================================
#  PASO 2 · CONSEGUIR LOS DATOS
#  Mensajes inventados. 1 = SPAM, 0 = NORMAL
# ==============================================================================
mensajes = [                                      # lista de tuplas (texto, etiqueta)
    ("Has ganado un premio gratis, haz clic aquí ya", 1),           # spam
    ("Oferta exclusiva: dinero gratis sin esfuerzo", 1),            # spam
    ("Gana dinero rápido desde casa, oferta limitada", 1),          # spam
    ("Premio de 1000 euros, reclama tu regalo gratis", 1),          # spam
    ("Haz clic para ganar un iPhone gratis hoy", 1),                # spam
    ("Oferta increíble, descuento del 90% solo hoy", 1),            # spam
    ("Felicidades, eres el ganador del sorteo, reclama tu premio", 1),  # spam
    ("Préstamo urgente sin papeles, dinero ya", 1),                 # spam
    ("Gratis gratis gratis, oferta para ti", 1),                    # spam
    ("Tu cuenta ha ganado un regalo, haz clic aquí", 1),            # spam
    ("Compra ahora con descuento exclusivo y gana premios", 1),     # spam
    ("Último aviso: reclama tu dinero gratis hoy", 1),              # spam
    ("Hola, ¿quedamos mañana para comer?", 0),                      # normal
    ("Te envío el informe de la reunión del lunes", 0),             # normal
    ("¿Puedes revisar el documento antes de la reunión?", 0),       # normal
    ("Mañana no puedo ir, nos vemos el jueves", 0),                 # normal
    ("He subido las fotos de la excursión", 0),                     # normal
    ("La reunión se cambia a las 10 de la mañana", 0),              # normal
    ("Gracias por la ayuda con el proyecto", 0),                    # normal
    ("¿Has visto el partido de ayer?", 0),                          # normal
    ("Recuerda comprar pan al volver a casa", 0),                   # normal
    ("Te paso el enlace del documento compartido", 0),              # normal
    ("El sensor del salón marca 22 grados", 0),                     # normal
    ("Nos vemos en la oficina a las nueve", 0),                     # normal
]                                                 # fin de la lista
textos = [m[0] for m in mensajes]                 # solo los textos (posición 0 de cada tupla)
y = np.array([m[1] for m in mensajes])            # solo las etiquetas (posición 1), como array de numpy
print(f"{len(textos)} mensajes: {y.sum()} spam y {len(y) - y.sum()} normales")  # recuento


# ==============================================================================
#  PASO 3 · PREPARAR: TEXTO -> NÚMEROS     ★ ESPECÍFICO DE TEXTO
#  CountVectorizer crea una columna por cada palabra distinta y cuenta
#  cuántas veces aparece en cada mensaje.
# ==============================================================================
textos_train, textos_test, y_train, y_test = train_test_split(  # separamos los mensajes
    textos, y, test_size=0.25, random_state=42, stratify=y      # stratify = misma proporción de spam en los dos grupos
)                                                 # fin de la llamada

vectorizador = CountVectorizer(lowercase=True)    # pasa todo a minúsculas antes de contar
X_train = vectorizador.fit_transform(textos_train)    # aprende el vocabulario
X_test = vectorizador.transform(textos_test)          # usa el mismo vocabulario

print(f"Vocabulario aprendido: {len(vectorizador.vocabulary_)} palabras distintas")  # tamaño del vocabulario
print("Ejemplo de palabras:", list(vectorizador.vocabulary_)[:10])  # 10 palabras de ejemplo


# ==============================================================================
#  PASO 4 · CREAR EL MODELO               ★ ESPECÍFICO DE ESTE MODELO
#  alpha = "suavizado": evita que una palabra nunca vista dé probabilidad 0
# ==============================================================================
modelo = MultinomialNB(alpha=1.0)                 # Naive Bayes con suavizado normal


# ==============================================================================
#  PASO 5 · ENTRENAR (cuenta palabras en spam y en normales)
# ==============================================================================
modelo.fit(X_train, y_train)                      # aprende la frecuencia de cada palabra en cada clase


# ==============================================================================
#  PASO 6 · PREDECIR MENSAJES NUEVOS
# ==============================================================================
nuevos = [                                        # mensajes que el modelo no ha visto
    "Gana un premio gratis haciendo clic",        # parece spam
    "¿Nos vemos en la reunión de mañana?",        # parece normal
    "Oferta: dinero rápido sin esfuerzo",         # parece spam
    "Te mando el documento del proyecto",         # parece normal
]                                                 # fin de la lista
X_nuevos = vectorizador.transform(nuevos)         # los convertimos a números con el mismo vocabulario
print("\nMensajes nuevos:")                       # título
for texto, p in zip(nuevos, modelo.predict_proba(X_nuevos)[:, 1]):  # p = probabilidad de spam de cada mensaje
    etiqueta = "SPAM  " if p > 0.5 else "NORMAL"  # más del 50 % -> spam
    print(f"   [{etiqueta}] ({p * 100:3.0f}% spam)  {texto}")  # resultado


# ==============================================================================
#  PASO 7 · EVALUAR
# ==============================================================================
predicciones = modelo.predict(X_test)             # predicción para los mensajes de prueba
acierto = accuracy_score(y_test, predicciones)    # proporción de aciertos
print(f"\nAcierta el {acierto * 100:.0f}% de los mensajes de prueba")  # en %
print("Matriz de confusión:\n", confusion_matrix(y_test, predicciones))  # tabla de aciertos/fallos

# ★ ESPECÍFICO: ¿qué palabras delatan más el spam?
palabras = np.array(vectorizador.get_feature_names_out())  # todas las palabras del vocabulario
peso = modelo.feature_log_prob_[1] - modelo.feature_log_prob_[0]   # spam vs normal: positivo = más típica de spam
orden = np.argsort(peso)                          # posiciones ordenadas de menor a mayor peso
print("\nPalabras más 'spam':  ", ", ".join(palabras[orden[-8:]][::-1]))  # las 8 con más peso, de mayor a menor
print("Palabras más 'normal':", ", ".join(palabras[orden[:8]]))         # las 8 con menos peso


# ==============================================================================
#  PASO 8 · VISUALIZAR
# ==============================================================================
top = np.concatenate([orden[:8], orden[-8:]])     # las 8 más "normales" y las 8 más "spam"
colores = ["royalblue"] * 8 + ["orangered"] * 8   # 8 azules + 8 rojas
plt.figure(figsize=(9, 6))                        # ventana de 9 x 6
plt.barh(palabras[top], peso[top], color=colores) # barras horizontales: una por palabra
plt.axvline(0, color="k")                         # línea vertical negra en el 0
plt.title("Azul = palabras de mensajes normales · Rojo = palabras de spam")  # título
plt.xlabel("<- más NORMAL        más SPAM ->")    # eje horizontal
plt.tight_layout()                                # ajusta márgenes


# ==============================================================================
#  EXPLICACIÓN DEL GRÁFICO EN UN .TXT  (se crea y se abre al ejecutar)
# ==============================================================================
explicacion = f"""EXPLICACIÓN DEL GRÁFICO · 13 NAIVE BAYES (DETECTOR DE SPAM)
==========================================================

¿QUÉ SE VE?
- Un gráfico de BARRAS HORIZONTALES. Cada barra es una PALABRA del vocabulario.
- Se muestran 16 palabras: las 8 más típicas de mensajes NORMALES y las 8 más típicas de SPAM.
- Eje horizontal: el "peso" de la palabra = cuánto más probable es que aparezca en spam
  que en un mensaje normal (en escala logarítmica).
    Barras hacia la DERECHA (ROJAS): palabras que delatan el SPAM.
    Barras hacia la IZQUIERDA (AZULES): palabras típicas de mensajes NORMALES.
- La línea negra vertical es el 0: una palabra ahí sería neutra (igual en los dos tipos).

¿CÓMO SE INTERPRETA?
- Cuanto más larga la barra, más "pista" da esa palabra al modelo.
- Palabras como "gratis", "premio", "oferta" o "dinero" suelen salir en rojo.
- Palabras como "reunión", "documento" o "mañana" suelen salir en azul.
- Para decidir, el modelo suma los pesos de todas las palabras de un mensaje: si gana
  el lado rojo, lo marca como SPAM.

RESULTADOS DE ESTA EJECUCIÓN
- Palabras más spam: {", ".join(palabras[orden[-8:]][::-1])}
- Palabras más normales: {", ".join(palabras[orden[:8]])}
- Acierto con los mensajes de prueba: {acierto * 100:.0f} %
"""                                               # texto con la explicación
ruta_txt = os.path.splitext(os.path.abspath(__file__))[0] + "_explicacion.txt"  # misma carpeta y nombre que este .py + _explicacion.txt
with open(ruta_txt, "w", encoding="utf-8") as archivo:  # crea el .txt
    archivo.write(explicacion)                    # escribe la explicación
print(f"\nExplicación del gráfico guardada en: {ruta_txt}")  # avisamos de dónde está
os.startfile(ruta_txt)                            # abre el .txt en el Bloc de notas (Windows)

plt.show()                                        # muestra el gráfico
