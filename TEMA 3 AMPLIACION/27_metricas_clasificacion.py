# ==============================================================================
#  EJEMPLO 27 · MÉTRICAS DE CLASIFICACIÓN Y DATOS DESEQUILIBRADOS
#  Familia: TRUCOS PRÁCTICOS -> evaluar bien
# ------------------------------------------------------------------------------
#  ¿QUÉ HACE?
#    Detecta averías en una máquina a partir de vibración y temperatura.
#    Solo el 5 % de las lecturas son avería. Veremos por qué el "% de
#    aciertos" (accuracy) ENGAÑA y qué métricas usar en su lugar.
#
#  LAS MÉTRICAS, EXPLICADAS:
#    - Accuracy  : % de aciertos totales.
#    - Precision : de las veces que dijo "AVERÍA", ¿cuántas lo eran?
#                  (pocas falsas alarmas)
#    - Recall    : de las averías reales, ¿cuántas encontró?
#                  (que no se le escapen)
#    - F1        : la media equilibrada de precision y recall.
#    - ROC-AUC   : de 0,5 (tirar una moneda) a 1 (perfecto). No depende del umbral.
#
#  IDEA PARA TONTITOS:
#    Un "detector" que SIEMPRE dice "todo bien" acierta el 95 %... ¡y no
#    encuentra ni una avería! Es como un detector de humo sin pilas:
#    casi nunca se equivoca, pero no sirve para nada.
#
#  ★ LO ESPECIAL:
#    - class_weight="balanced": le dice al modelo que los fallos raros importan más.
#    - El UMBRAL (0,5 por defecto) se puede mover con predict_proba.
# ==============================================================================


# ==============================================================================
#  PASO 1 · IMPORTAR LIBRERÍAS
# ==============================================================================
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier

# ★ ESPECÍFICO: las métricas
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, classification_report,
                             ConfusionMatrixDisplay, RocCurveDisplay,
                             PrecisionRecallDisplay)


# ==============================================================================
#  PASO 2 · CONSEGUIR LOS DATOS (muy desequilibrados: 95 % normal, 5 % avería)
# ==============================================================================
rng = np.random.default_rng(3)
n_normal, n_averia = 1900, 100
normal = np.column_stack([rng.normal(2.0, 0.8, n_normal), rng.normal(55, 6, n_normal)])
averia = np.column_stack([rng.normal(3.6, 0.9, n_averia), rng.normal(66, 7, n_averia)])
X = np.vstack([normal, averia])            # columnas: vibración (mm/s), temperatura (°C)
y = np.array([0] * n_normal + [1] * n_averia)
print(f"Lecturas: {len(y)}  ·  averías: {y.sum()} ({y.mean() * 100:.0f} %)")


# ==============================================================================
#  PASO 3 · PREPARAR
#  stratify=y -> mantiene el 5 % de averías tanto en entrenamiento como en prueba
# ==============================================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=0)


# ==============================================================================
#  PASO 4 · CREAR LOS MODELOS
# ==============================================================================
tonto = DummyClassifier(strategy="most_frequent")          # siempre dice "normal"
normalito = make_pipeline(StandardScaler(), LogisticRegression())
equilibrado = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced"))  # ★


# ==============================================================================
#  PASO 5 y 6 · ENTRENAR Y PREDECIR
#  PASO 7 · EVALUAR
# ==============================================================================
def informe(nombre, modelo):
    modelo.fit(X_train, y_train)
    p = modelo.predict(X_test)
    prob = modelo.predict_proba(X_test)[:, 1]
    print(f"{nombre:<22} acc {accuracy_score(y_test, p):5.2f} | "
          f"prec {precision_score(y_test, p, zero_division=0):5.2f} | "
          f"recall {recall_score(y_test, p):5.2f} | "
          f"F1 {f1_score(y_test, p):5.2f} | "
          f"AUC {roc_auc_score(y_test, prob):5.2f}")

print()
informe("Tonto (siempre normal)", tonto)
informe("Logística normal", normalito)
informe("Logística balanced", equilibrado)
print("\n¡El tonto tiene accuracy 0,95 y recall 0! Por eso no basta con mirar accuracy.")

print("\nInforme completo del modelo equilibrado:")
print(classification_report(y_test, equilibrado.predict(X_test), target_names=["normal", "avería"]))

# ★ Mover el umbral: más bajo = encuentra más averías pero da más falsas alarmas
prob = normalito.predict_proba(X_test)[:, 1]
print("Moviendo el umbral del modelo normal:")
for umbral in [0.5, 0.3, 0.15, 0.05]:
    p = (prob >= umbral).astype(int)
    print(f"   umbral {umbral:4.2f} -> precision {precision_score(y_test, p, zero_division=0):.2f}  "
          f"recall {recall_score(y_test, p):.2f}  falsas alarmas {np.sum((p == 1) & (y_test == 0))}")


# ==============================================================================
#  PASO 8 · VISUALIZAR
# ==============================================================================
fig, ejes = plt.subplots(1, 4, figsize=(20, 4.5))
ConfusionMatrixDisplay.from_estimator(normalito, X_test, y_test, display_labels=["normal", "avería"],
                                      ax=ejes[0], colorbar=False)
ejes[0].set_title("Logística normal")
ConfusionMatrixDisplay.from_estimator(equilibrado, X_test, y_test, display_labels=["normal", "avería"],
                                      ax=ejes[1], colorbar=False)
ejes[1].set_title("Logística balanced")
RocCurveDisplay.from_estimator(equilibrado, X_test, y_test, ax=ejes[2])
ejes[2].plot([0, 1], [0, 1], "k--", label="moneda al aire")
ejes[2].set_title("Curva ROC")
ejes[2].legend()
PrecisionRecallDisplay.from_estimator(equilibrado, X_test, y_test, ax=ejes[3])
ejes[3].set_title("Precision vs Recall")
plt.tight_layout()
plt.show()
