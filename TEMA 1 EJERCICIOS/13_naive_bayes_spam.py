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
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix

# ★ ESPECÍFICO: convertir texto en números
from sklearn.feature_extraction.text import CountVectorizer

# ★ ESPECÍFICO DE ESTE MODELO
from sklearn.naive_bayes import MultinomialNB


# ==============================================================================
#  PASO 2 · CONSEGUIR LOS DATOS
#  Mensajes inventados. 1 = SPAM, 0 = NORMAL
# ==============================================================================
mensajes = [
    ("Has ganado un premio gratis, haz clic aquí ya", 1),
    ("Oferta exclusiva: dinero gratis sin esfuerzo", 1),
    ("Gana dinero rápido desde casa, oferta limitada", 1),
    ("Premio de 1000 euros, reclama tu regalo gratis", 1),
    ("Haz clic para ganar un iPhone gratis hoy", 1),
    ("Oferta increíble, descuento del 90% solo hoy", 1),
    ("Felicidades, eres el ganador del sorteo, reclama tu premio", 1),
    ("Préstamo urgente sin papeles, dinero ya", 1),
    ("Gratis gratis gratis, oferta para ti", 1),
    ("Tu cuenta ha ganado un regalo, haz clic aquí", 1),
    ("Compra ahora con descuento exclusivo y gana premios", 1),
    ("Último aviso: reclama tu dinero gratis hoy", 1),
    ("Hola, ¿quedamos mañana para comer?", 0),
    ("Te envío el informe de la reunión del lunes", 0),
    ("¿Puedes revisar el documento antes de la reunión?", 0),
    ("Mañana no puedo ir, nos vemos el jueves", 0),
    ("He subido las fotos de la excursión", 0),
    ("La reunión se cambia a las 10 de la mañana", 0),
    ("Gracias por la ayuda con el proyecto", 0),
    ("¿Has visto el partido de ayer?", 0),
    ("Recuerda comprar pan al volver a casa", 0),
    ("Te paso el enlace del documento compartido", 0),
    ("El sensor del salón marca 22 grados", 0),
    ("Nos vemos en la oficina a las nueve", 0),
]
textos = [m[0] for m in mensajes]
y = np.array([m[1] for m in mensajes])
print(f"{len(textos)} mensajes: {y.sum()} spam y {len(y) - y.sum()} normales")


# ==============================================================================
#  PASO 3 · PREPARAR: TEXTO -> NÚMEROS     ★ ESPECÍFICO DE TEXTO
#  CountVectorizer crea una columna por cada palabra distinta y cuenta
#  cuántas veces aparece en cada mensaje.
# ==============================================================================
textos_train, textos_test, y_train, y_test = train_test_split(
    textos, y, test_size=0.25, random_state=42, stratify=y
)

vectorizador = CountVectorizer(lowercase=True)
X_train = vectorizador.fit_transform(textos_train)    # aprende el vocabulario
X_test = vectorizador.transform(textos_test)          # usa el mismo vocabulario

print(f"Vocabulario aprendido: {len(vectorizador.vocabulary_)} palabras distintas")
print("Ejemplo de palabras:", list(vectorizador.vocabulary_)[:10])


# ==============================================================================
#  PASO 4 · CREAR EL MODELO               ★ ESPECÍFICO DE ESTE MODELO
#  alpha = "suavizado": evita que una palabra nunca vista dé probabilidad 0
# ==============================================================================
modelo = MultinomialNB(alpha=1.0)


# ==============================================================================
#  PASO 5 · ENTRENAR (cuenta palabras en spam y en normales)
# ==============================================================================
modelo.fit(X_train, y_train)


# ==============================================================================
#  PASO 6 · PREDECIR MENSAJES NUEVOS
# ==============================================================================
nuevos = [
    "Gana un premio gratis haciendo clic",
    "¿Nos vemos en la reunión de mañana?",
    "Oferta: dinero rápido sin esfuerzo",
    "Te mando el documento del proyecto",
]
X_nuevos = vectorizador.transform(nuevos)
print("\nMensajes nuevos:")
for texto, p in zip(nuevos, modelo.predict_proba(X_nuevos)[:, 1]):
    etiqueta = "SPAM  " if p > 0.5 else "NORMAL"
    print(f"   [{etiqueta}] ({p * 100:3.0f}% spam)  {texto}")


# ==============================================================================
#  PASO 7 · EVALUAR
# ==============================================================================
predicciones = modelo.predict(X_test)
print(f"\nAcierta el {accuracy_score(y_test, predicciones) * 100:.0f}% de los mensajes de prueba")
print("Matriz de confusión:\n", confusion_matrix(y_test, predicciones))

# ★ ESPECÍFICO: ¿qué palabras delatan más el spam?
palabras = np.array(vectorizador.get_feature_names_out())
peso = modelo.feature_log_prob_[1] - modelo.feature_log_prob_[0]   # spam vs normal
orden = np.argsort(peso)
print("\nPalabras más 'spam':  ", ", ".join(palabras[orden[-8:]][::-1]))
print("Palabras más 'normal':", ", ".join(palabras[orden[:8]]))


# ==============================================================================
#  PASO 8 · VISUALIZAR
# ==============================================================================
top = np.concatenate([orden[:8], orden[-8:]])
colores = ["royalblue"] * 8 + ["orangered"] * 8
plt.figure(figsize=(9, 6))
plt.barh(palabras[top], peso[top], color=colores)
plt.axvline(0, color="k")
plt.title("Azul = palabras de mensajes normales · Rojo = palabras de spam")
plt.xlabel("<- más NORMAL        más SPAM ->")
plt.tight_layout()
plt.show()
