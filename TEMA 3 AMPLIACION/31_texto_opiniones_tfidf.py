# ==============================================================================
#  EJEMPLO 31 · OPINIONES POSITIVAS O NEGATIVAS (TF-IDF + REGRESIÓN LOGÍSTICA)
#  Familia: APRENDIZAJE SUPERVISADO -> CLASIFICACIÓN DE TEXTO
# ------------------------------------------------------------------------------
#  ¿QUÉ HACE?
#    Lee opiniones de clientes de un restaurante y dice si son buenas o malas.
#    Es la continuación del ejemplo 13 (spam con Naive Bayes).
#
#  ¿CÓMO APRENDE?
#    1. TF-IDF convierte cada frase en números:
#       - TF  : cuántas veces sale cada palabra en la frase
#       - IDF : premia las palabras RARAS (que dicen mucho) y castiga las
#               muy comunes ("el", "la", "de"), que no dicen nada.
#    2. ngram_range=(1, 2) mira también PAREJAS de palabras:
#       "no" + "bueno" -> "no bueno", ¡que es lo contrario de "bueno"!
#    3. Una regresión logística aprende qué palabras empujan a cada lado.
#
#  IDEA PARA TONTITOS:
#    Un subrayador: marca las palabras importantes de cada opinión
#    ("riquísimo", "horrible", "no volveré") y según cuáles salgan decide.
#
#  ★ LO ESPECIAL:
#    - TfidfVectorizer en lugar de CountVectorizer.
#    - Podemos ver las palabras más "positivas" y más "negativas".
# ==============================================================================


# ==============================================================================
#  PASO 1 · IMPORTAR LIBRERÍAS
# ==============================================================================
import os                                       # para crear y abrir el .txt con la explicación del gráfico
import numpy as np                              # cálculos con números
import matplotlib.pyplot as plt                 # gráficos
from sklearn.model_selection import train_test_split, cross_val_score  # separar datos y validación cruzada
from sklearn.pipeline import make_pipeline      # unir pasos
from sklearn.metrics import accuracy_score, classification_report  # métricas
from sklearn.naive_bayes import MultinomialNB   # Naive Bayes (para comparar con el ejemplo 13)

# ★ ESPECÍFICO
from sklearn.feature_extraction.text import TfidfVectorizer  # texto -> números con TF-IDF
from sklearn.linear_model import LogisticRegression  # regresión logística


# ==============================================================================
#  PASO 2 · CONSEGUIR LOS DATOS
#  Fabricamos opiniones combinando trozos de frases (en un caso real vendrían
#  de un CSV con pd.read_csv).
# ==============================================================================
rng = np.random.default_rng(2)                  # generador aleatorio con semilla 2
cosas = ["la comida", "el servicio", "el camarero", "la paella", "el postre", "el local",
         "la terraza", "el precio", "la carne", "el pescado"]  # de qué se habla
bueno = ["estaba riquísima", "fue excelente", "muy amable", "espectacular", "de diez",
         "buenísimo", "muy recomendable", "genial", "me encantó", "perfecto"]  # trozos positivos
malo = ["estaba fría", "fue horrible", "muy lento", "un desastre", "carísimo",
        "malísimo", "no lo recomiendo", "decepcionante", "sucio", "tardaron una hora"]  # trozos negativos
final_bueno = ["Volveremos seguro.", "Repetiremos.", "Cinco estrellas.", "", "¡Gracias!"]  # finales positivos
final_malo = ["No volveré.", "Una pena.", "Nunca más.", "", "Qué decepción."]  # finales negativos
negaciones_buenas = ["no estaba bueno", "no fue agradable", "no me gustó nada"]  # negaciones que suenan bien pero son malas
negaciones_malas = ["no estaba mal", "no fue caro", "no tardaron nada"]  # negaciones que suenan mal pero son buenas

textos, etiquetas = [], []                      # listas donde guardamos las opiniones y si son positivas (1) o no (0)
for _ in range(600):                            # fabricamos 600 opiniones
    positivo = rng.random() < 0.5               # 50 % positivas, 50 % negativas
    trozos = []                                 # trozos de esta opinión
    for _ in range(rng.integers(1, 3)):         # 1 o 2 trozos
        lista = bueno if positivo else malo     # elegimos de la lista que toca
        if rng.random() < 0.15:                                  # a veces, negaciones
            lista = negaciones_malas if positivo else negaciones_buenas
        trozos.append(f"{rng.choice(cosas)} {rng.choice(lista)}")  # "la paella estaba riquísima"
    if rng.random() < 0.15:                                      # ruido: mezcla de opiniones
        trozos.append(f"aunque {rng.choice(cosas)} {rng.choice(malo if positivo else bueno)}")
    frase = ", ".join(trozos).capitalize() + ". " + rng.choice(final_bueno if positivo else final_malo)  # une los trozos, mayúscula inicial y final
    textos.append(frase.strip())                # guardamos la frase sin espacios sobrantes
    etiquetas.append(int(positivo))             # y su etiqueta (True -> 1, False -> 0)

print("Algunas opiniones:")                     # título
for t, e in list(zip(textos, etiquetas))[:5]:   # las 5 primeras
    print(f"   [{'👍' if e else '👎'}] {t}")      # pulgar arriba o abajo y el texto


# ==============================================================================
#  PASO 3 · PREPARAR
# ==============================================================================
X_train, X_test, y_train, y_test = train_test_split(textos, etiquetas, test_size=0.25,  # 75 % / 25 %
                                                    stratify=etiquetas, random_state=0)  # misma proporción en los dos grupos


# ==============================================================================
#  PASO 4 · CREAR EL MODELO            ★ ESPECÍFICO
# ==============================================================================
modelo = make_pipeline(                         # cadena de dos pasos
    TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),  # palabras y parejas; que salgan al menos 2 veces; suaviza repeticiones
    LogisticRegression(C=5, max_iter=1000),     # logística algo "atrevida" (C=5)
)                                               # fin


# ==============================================================================
#  PASO 5 · ENTRENAR
# ==============================================================================
modelo.fit(X_train, y_train)                    # aprende el vocabulario y los pesos
vocab = modelo[0].get_feature_names_out()       # todas las palabras y parejas aprendidas
print(f"\nEl vocabulario tiene {len(vocab)} palabras y parejas de palabras")  # tamaño del vocabulario


# ==============================================================================
#  PASO 6 · PREDECIR OPINIONES NUEVAS
# ==============================================================================
nuevas = [                                      # opiniones que el modelo no ha visto
    "La paella estaba riquísima y el camarero muy amable",
    "Tardaron una hora y la carne estaba fría. No volveré.",
    "El postre no estaba mal, el precio genial",
    "Un desastre de servicio",
]                                               # fin
print("\nOpiniones nuevas:")                    # título
for frase, p in zip(nuevas, modelo.predict_proba(nuevas)[:, 1]):  # p = probabilidad de ser positiva
    print(f"   {'👍' if p > 0.5 else '👎'} ({p * 100:3.0f} % positiva)  {frase}")  # resultado


# ==============================================================================
#  PASO 7 · EVALUAR (y comparar con Naive Bayes del ejemplo 13)
# ==============================================================================
pred = modelo.predict(X_test)                   # predicciones para las opiniones de prueba
acierto = accuracy_score(y_test, pred)          # proporción de aciertos
print(f"\nTF-IDF + logística: acierta el {acierto * 100:.1f} %")  # en %
print(classification_report(y_test, pred, target_names=["negativa", "positiva"]))  # informe por clase

nb = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2), MultinomialNB())  # alternativa con Naive Bayes
print(f"Validación cruzada -> logística {cross_val_score(modelo, textos, etiquetas, cv=5).mean():.3f}  ·  "
      f"Naive Bayes {cross_val_score(nb, textos, etiquetas, cv=5).mean():.3f}")  # comparación con validación cruzada


# ==============================================================================
#  PASO 8 · VISUALIZAR: las palabras que más pesan
# ==============================================================================
coefs = modelo[-1].coef_[0]                     # peso de cada palabra/pareja en la logística
orden = np.argsort(coefs)                       # posiciones de menor a mayor peso
top = np.concatenate([orden[:12], orden[-12:]]) # las 12 más negativas y las 12 más positivas
plt.figure(figsize=(9, 8))                      # ventana de 9 x 8
plt.barh(vocab[top], coefs[top], color=["tab:red"] * 12 + ["tab:green"] * 12)  # barras: rojas las negativas, verdes las positivas
plt.axvline(0, color="k")                       # línea vertical en el 0
plt.title("Palabras más negativas (rojo) y más positivas (verde)")  # título
plt.tight_layout()                              # ajusta márgenes


# ==============================================================================
#  EXPLICACIÓN DEL GRÁFICO EN UN .TXT  (se crea y se abre al ejecutar)
# ==============================================================================
explicacion = f"""EXPLICACIÓN DEL GRÁFICO · 31 OPINIONES POSITIVAS O NEGATIVAS (TF-IDF)
====================================================================

¿QUÉ SE VE?
- Un gráfico de BARRAS HORIZONTALES con 24 "términos" del vocabulario: las 12 palabras (o
  parejas de palabras) más NEGATIVAS y las 12 más POSITIVAS según el modelo.
- Algunos términos son DOS palabras juntas (por ejemplo "no volveré" o "estaba fría"):
  son los "bigramas" que crea ngram_range=(1, 2).
- Eje horizontal: el PESO que la regresión logística da a ese término.
    Barras ROJAS hacia la izquierda (peso negativo): si aparecen, la opinión tiende a ser MALA.
    Barras VERDES hacia la derecha (peso positivo): si aparecen, la opinión tiende a ser BUENA.
    La línea negra vertical es el 0 (término neutro).
- Cuanto más larga la barra, más "decide" ese término.

¿CÓMO SE INTERPRETA?
- Para clasificar una opinión, el modelo suma los pesos de los términos que contiene
  (multiplicados por su valor TF-IDF). Si el total sale positivo, la opinión es buena.
- Fíjate en las parejas con "no": "no estaba mal" o "no tardaron" pueden salir en VERDE,
  aunque "mal" o "tardaron" por separado sean negativas. Mirar parejas de palabras ayuda al
  modelo a entender las negaciones.

RESULTADOS DE ESTA EJECUCIÓN
- Tamaño del vocabulario: {len(vocab)} términos.
- Acierto con las opiniones de prueba: {acierto * 100:.1f} %
- Términos más positivos: {", ".join(vocab[orden[-5:]][::-1])}
- Términos más negativos: {", ".join(vocab[orden[:5]])}
"""                                             # texto con la explicación
ruta_txt = os.path.splitext(os.path.abspath(__file__))[0] + "_explicacion.txt"  # misma carpeta y nombre que este .py + _explicacion.txt
with open(ruta_txt, "w", encoding="utf-8") as archivo:  # crea el .txt
    archivo.write(explicacion)                  # escribe la explicación
print(f"\nExplicación del gráfico guardada en: {ruta_txt}")  # avisamos de dónde está
os.startfile(ruta_txt)                          # abre el .txt en el Bloc de notas (Windows)

plt.show()                                      # muestra el gráfico
