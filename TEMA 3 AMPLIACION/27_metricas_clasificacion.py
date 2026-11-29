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
import os                                       # para crear y abrir el .txt con la explicación del gráfico
import numpy as np                              # cálculos con números
import matplotlib.pyplot as plt                 # gráficos
from sklearn.model_selection import train_test_split  # separar entrenamiento y prueba
from sklearn.preprocessing import StandardScaler  # escalador
from sklearn.pipeline import make_pipeline      # unir escalado + modelo
from sklearn.linear_model import LogisticRegression  # regresión logística
from sklearn.dummy import DummyClassifier       # modelo "tonto" de referencia

# ★ ESPECÍFICO: las métricas
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,  # métricas numéricas
                             roc_auc_score, classification_report,                    # AUC e informe completo
                             ConfusionMatrixDisplay, RocCurveDisplay,                 # dibujos de matriz y curva ROC
                             PrecisionRecallDisplay)                                  # dibujo de precision-recall


# ==============================================================================
#  PASO 2 · CONSEGUIR LOS DATOS (muy desequilibrados: 95 % normal, 5 % avería)
# ==============================================================================
rng = np.random.default_rng(3)                  # generador aleatorio con semilla 3
n_normal, n_averia = 1900, 100                  # 1900 lecturas normales y 100 averías
normal = np.column_stack([rng.normal(2.0, 0.8, n_normal), rng.normal(55, 6, n_normal)])  # normales: vibración ~2, temperatura ~55
averia = np.column_stack([rng.normal(3.6, 0.9, n_averia), rng.normal(66, 7, n_averia)])  # averías: vibración ~3.6, temperatura ~66
X = np.vstack([normal, averia])            # columnas: vibración (mm/s), temperatura (°C)
y = np.array([0] * n_normal + [1] * n_averia)  # 1900 ceros seguidos de 100 unos
print(f"Lecturas: {len(y)}  ·  averías: {y.sum()} ({y.mean() * 100:.0f} %)")  # la media de 0/1 es la proporción de averías


# ==============================================================================
#  PASO 3 · PREPARAR
#  stratify=y -> mantiene el 5 % de averías tanto en entrenamiento como en prueba
# ==============================================================================
X_train, X_test, y_train, y_test = train_test_split(  # separamos
    X, y, test_size=0.3, stratify=y, random_state=0)  # 70 % / 30 %, misma proporción de averías


# ==============================================================================
#  PASO 4 · CREAR LOS MODELOS
# ==============================================================================
tonto = DummyClassifier(strategy="most_frequent")          # siempre dice "normal"
normalito = make_pipeline(StandardScaler(), LogisticRegression())  # logística normal
equilibrado = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced"))  # ★ da más peso a las averías


# ==============================================================================
#  PASO 5 y 6 · ENTRENAR Y PREDECIR
#  PASO 7 · EVALUAR
# ==============================================================================
resumen = {}                                    # guardamos las métricas de cada modelo para el .txt
def informe(nombre, modelo):                    # entrena un modelo y muestra sus métricas en una línea
    modelo.fit(X_train, y_train)                # entrena
    p = modelo.predict(X_test)                  # predicción 0/1
    prob = modelo.predict_proba(X_test)[:, 1]   # probabilidad de avería
    metricas = (accuracy_score(y_test, p), precision_score(y_test, p, zero_division=0),  # zero_division=0 evita aviso si nunca predice avería
                recall_score(y_test, p), f1_score(y_test, p), roc_auc_score(y_test, prob))
    resumen[nombre] = metricas                  # las guardamos
    print(f"{nombre:<22} acc {metricas[0]:5.2f} | "
          f"prec {metricas[1]:5.2f} | "
          f"recall {metricas[2]:5.2f} | "
          f"F1 {metricas[3]:5.2f} | "
          f"AUC {metricas[4]:5.2f}")            # una línea con las 5 métricas

print()                                         # línea en blanco
informe("Tonto (siempre normal)", tonto)        # modelo tonto
informe("Logística normal", normalito)          # logística normal
informe("Logística balanced", equilibrado)      # logística equilibrada
print("\n¡El tonto tiene accuracy 0,95 y recall 0! Por eso no basta con mirar accuracy.")  # conclusión

print("\nInforme completo del modelo equilibrado:")  # título
print(classification_report(y_test, equilibrado.predict(X_test), target_names=["normal", "avería"]))  # tabla con precision/recall/F1 por clase

# ★ Mover el umbral: más bajo = encuentra más averías pero da más falsas alarmas
prob = normalito.predict_proba(X_test)[:, 1]    # probabilidades del modelo normal
print("Moviendo el umbral del modelo normal:")  # título
for umbral in [0.5, 0.3, 0.15, 0.05]:           # varios umbrales
    p = (prob >= umbral).astype(int)            # avería si la probabilidad supera el umbral
    print(f"   umbral {umbral:4.2f} -> precision {precision_score(y_test, p, zero_division=0):.2f}  "
          f"recall {recall_score(y_test, p):.2f}  falsas alarmas {np.sum((p == 1) & (y_test == 0))}")  # falsas alarmas = dijo avería y era normal


# ==============================================================================
#  PASO 8 · VISUALIZAR
# ==============================================================================
fig, ejes = plt.subplots(1, 4, figsize=(20, 4.5))  # cuatro gráficos en fila
ConfusionMatrixDisplay.from_estimator(normalito, X_test, y_test, display_labels=["normal", "avería"],  # matriz de confusión del modelo normal
                                      ax=ejes[0], colorbar=False)
ejes[0].set_title("Logística normal")           # título
ConfusionMatrixDisplay.from_estimator(equilibrado, X_test, y_test, display_labels=["normal", "avería"],  # matriz del modelo equilibrado
                                      ax=ejes[1], colorbar=False)
ejes[1].set_title("Logística balanced")         # título
RocCurveDisplay.from_estimator(equilibrado, X_test, y_test, ax=ejes[2])  # curva ROC del equilibrado
ejes[2].plot([0, 1], [0, 1], "k--", label="moneda al aire")  # diagonal = adivinar al azar
ejes[2].set_title("Curva ROC")                  # título
ejes[2].legend()                                # leyenda
PrecisionRecallDisplay.from_estimator(equilibrado, X_test, y_test, ax=ejes[3])  # curva precision-recall
ejes[3].set_title("Precision vs Recall")        # título
plt.tight_layout()                              # ajusta márgenes


# ==============================================================================
#  EXPLICACIÓN DEL GRÁFICO EN UN .TXT  (se crea y se abre al ejecutar)
# ==============================================================================
tabla = "".join(f"- {n:<22} acc {m[0]:.2f} | prec {m[1]:.2f} | recall {m[2]:.2f} | F1 {m[3]:.2f} | AUC {m[4]:.2f}\n"
                for n, m in resumen.items())    # una línea por modelo
explicacion = f"""EXPLICACIÓN DEL GRÁFICO · 27 MÉTRICAS DE CLASIFICACIÓN (DATOS DESEQUILIBRADOS)
============================================================================

La ventana tiene CUATRO gráficos en fila.

GRÁFICOS 1 y 2: MATRICES DE CONFUSIÓN (logística normal y logística "balanced")
- Son tablas de 2x2. Filas = lo que ERA de verdad. Columnas = lo que DIJO el modelo.
    Arriba-izquierda: normales que dijo normales           -> aciertos.
    Arriba-derecha:   normales que dijo avería             -> FALSAS ALARMAS.
    Abajo-izquierda:  averías que dijo normales            -> AVERÍAS QUE SE LE ESCAPAN (lo peor).
    Abajo-derecha:    averías que dijo avería              -> averías encontradas.
- Color más oscuro = más casos en esa casilla.
- Compara las dos: la logística normal deja escapar muchas averías (abajo-izquierda alto).
  La "balanced" encuentra muchas más (abajo-derecha alto), a cambio de más falsas alarmas.

GRÁFICO 3: CURVA ROC (modelo balanced)
- Eje horizontal: tasa de falsas alarmas (de las normales, cuántas marca como avería).
- Eje vertical: tasa de averías encontradas (recall).
- Cada punto de la curva es un umbral distinto. La línea negra discontinua en diagonal es
  "tirar una moneda". Cuanto más se pega la curva a la esquina de ARRIBA-IZQUIERDA, mejor.
- El AUC (área bajo la curva, en la leyenda) resume la curva: 0,5 = moneda, 1 = perfecto.

GRÁFICO 4: PRECISION VS RECALL (modelo balanced)
- Eje horizontal: recall (de las averías reales, cuántas encuentra).
- Eje vertical: precision (de las veces que dice avería, cuántas lo son).
- Muestra el "tira y afloja": si quieres encontrar casi todas las averías (recall alto,
  a la derecha), la precision baja (más falsas alarmas). Cuanto más arriba esté la curva,
  mejor. Es más útil que la ROC cuando la clase rara es muy escasa.

RESULTADOS DE ESTA EJECUCIÓN
{tabla}- Fíjate en el modelo "tonto": accuracy altísima, pero recall 0 (no encuentra ninguna avería).
"""                                             # texto con la explicación
ruta_txt = os.path.splitext(os.path.abspath(__file__))[0] + "_explicacion.txt"  # misma carpeta y nombre que este .py + _explicacion.txt
with open(ruta_txt, "w", encoding="utf-8") as archivo:  # crea el .txt
    archivo.write(explicacion)                  # escribe la explicación
print(f"\nExplicación del gráfico guardada en: {ruta_txt}")  # avisamos de dónde está
os.startfile(ruta_txt)                          # abre el .txt en el Bloc de notas (Windows)

plt.show()                                      # muestra el gráfico
