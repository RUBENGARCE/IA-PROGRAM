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
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, classification_report
from sklearn.naive_bayes import MultinomialNB

# ★ ESPECÍFICO
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


# ==============================================================================
#  PASO 2 · CONSEGUIR LOS DATOS
#  Fabricamos opiniones combinando trozos de frases (en un caso real vendrían
#  de un CSV con pd.read_csv).
# ==============================================================================
rng = np.random.default_rng(2)
cosas = ["la comida", "el servicio", "el camarero", "la paella", "el postre", "el local",
         "la terraza", "el precio", "la carne", "el pescado"]
bueno = ["estaba riquísima", "fue excelente", "muy amable", "espectacular", "de diez",
         "buenísimo", "muy recomendable", "genial", "me encantó", "perfecto"]
malo = ["estaba fría", "fue horrible", "muy lento", "un desastre", "carísimo",
        "malísimo", "no lo recomiendo", "decepcionante", "sucio", "tardaron una hora"]
final_bueno = ["Volveremos seguro.", "Repetiremos.", "Cinco estrellas.", "", "¡Gracias!"]
final_malo = ["No volveré.", "Una pena.", "Nunca más.", "", "Qué decepción."]
negaciones_buenas = ["no estaba bueno", "no fue agradable", "no me gustó nada"]
negaciones_malas = ["no estaba mal", "no fue caro", "no tardaron nada"]

textos, etiquetas = [], []
for _ in range(600):
    positivo = rng.random() < 0.5
    trozos = []
    for _ in range(rng.integers(1, 3)):
        lista = bueno if positivo else malo
        if rng.random() < 0.15:                                  # a veces, negaciones
            lista = negaciones_malas if positivo else negaciones_buenas
        trozos.append(f"{rng.choice(cosas)} {rng.choice(lista)}")
    if rng.random() < 0.15:                                      # ruido: mezcla de opiniones
        trozos.append(f"aunque {rng.choice(cosas)} {rng.choice(malo if positivo else bueno)}")
    frase = ", ".join(trozos).capitalize() + ". " + rng.choice(final_bueno if positivo else final_malo)
    textos.append(frase.strip())
    etiquetas.append(int(positivo))

print("Algunas opiniones:")
for t, e in list(zip(textos, etiquetas))[:5]:
    print(f"   [{'👍' if e else '👎'}] {t}")


# ==============================================================================
#  PASO 3 · PREPARAR
# ==============================================================================
X_train, X_test, y_train, y_test = train_test_split(textos, etiquetas, test_size=0.25,
                                                    stratify=etiquetas, random_state=0)


# ==============================================================================
#  PASO 4 · CREAR EL MODELO            ★ ESPECÍFICO
# ==============================================================================
modelo = make_pipeline(
    TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
    LogisticRegression(C=5, max_iter=1000),
)


# ==============================================================================
#  PASO 5 · ENTRENAR
# ==============================================================================
modelo.fit(X_train, y_train)
vocab = modelo[0].get_feature_names_out()
print(f"\nEl vocabulario tiene {len(vocab)} palabras y parejas de palabras")


# ==============================================================================
#  PASO 6 · PREDECIR OPINIONES NUEVAS
# ==============================================================================
nuevas = [
    "La paella estaba riquísima y el camarero muy amable",
    "Tardaron una hora y la carne estaba fría. No volveré.",
    "El postre no estaba mal, el precio genial",
    "Un desastre de servicio",
]
print("\nOpiniones nuevas:")
for frase, p in zip(nuevas, modelo.predict_proba(nuevas)[:, 1]):
    print(f"   {'👍' if p > 0.5 else '👎'} ({p * 100:3.0f} % positiva)  {frase}")


# ==============================================================================
#  PASO 7 · EVALUAR (y comparar con Naive Bayes del ejemplo 13)
# ==============================================================================
pred = modelo.predict(X_test)
print(f"\nTF-IDF + logística: acierta el {accuracy_score(y_test, pred) * 100:.1f} %")
print(classification_report(y_test, pred, target_names=["negativa", "positiva"]))

nb = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2), MultinomialNB())
print(f"Validación cruzada -> logística {cross_val_score(modelo, textos, etiquetas, cv=5).mean():.3f}  ·  "
      f"Naive Bayes {cross_val_score(nb, textos, etiquetas, cv=5).mean():.3f}")


# ==============================================================================
#  PASO 8 · VISUALIZAR: las palabras que más pesan
# ==============================================================================
coefs = modelo[-1].coef_[0]
orden = np.argsort(coefs)
top = np.concatenate([orden[:12], orden[-12:]])
plt.figure(figsize=(9, 8))
plt.barh(vocab[top], coefs[top], color=["tab:red"] * 12 + ["tab:green"] * 12)
plt.axvline(0, color="k")
plt.title("Palabras más negativas (rojo) y más positivas (verde)")
plt.tight_layout()
plt.show()
