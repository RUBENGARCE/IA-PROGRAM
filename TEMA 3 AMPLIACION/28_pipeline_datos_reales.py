# ==============================================================================
#  EJEMPLO 28 · PIPELINE CON DATOS "SUCIOS" (huecos, texto y números)
#  Familia: TRUCOS PRÁCTICOS -> preparar datos como en la vida real
# ------------------------------------------------------------------------------
#  ¿QUÉ HACE?
#    Predice si un cliente se dará de baja de su compañía de luz.
#    Los datos son como los de verdad:
#      - columnas de NÚMEROS (edad, factura, meses de cliente)
#      - columnas de TEXTO   (tipo de tarifa, provincia)
#      - HUECOS vacíos (NaN) que hay que rellenar
#
#  ¿CÓMO FUNCIONA?
#    - SimpleImputer   : rellena los huecos (con la media, la mediana, lo más frecuente…)
#    - OneHotEncoder   : convierte texto en columnas de 0/1
#                        tarifa = "nocturna"  ->  [0, 1, 0]
#    - StandardScaler  : pone los números en la misma escala
#    - ColumnTransformer: aplica cada cosa a SUS columnas
#    - Pipeline        : lo encadena todo con el modelo en UN solo objeto
#
#  IDEA PARA TONTITOS:
#    Una cadena de montaje: entra el dato sucio por un lado, pasa por la
#    "lavadora" (imputer), la "traductora" (encoder), la "balanza" (scaler)
#    y sale una predicción por el otro. Siempre en el mismo orden.
#
#  ★ LO ESPECIAL:
#    - Evita la FUGA DE DATOS: el escalador solo aprende de los datos de
#      entrenamiento, también dentro de la validación cruzada.
#    - Se guarda entero con joblib (ejemplo 22) y funciona con datos nuevos.
# ==============================================================================


# ==============================================================================
#  PASO 1 · IMPORTAR LIBRERÍAS
# ==============================================================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, f1_score

# ★ ESPECÍFICO: las piezas de la cadena de montaje
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression


# ==============================================================================
#  PASO 2 · CONSEGUIR LOS DATOS (inventados, pero con huecos y texto)
# ==============================================================================
rng = np.random.default_rng(5)
n = 1000
df = pd.DataFrame({
    "edad": rng.integers(18, 85, n).astype(float),
    "factura_mensual": rng.normal(70, 25, n).clip(15, 200).round(2),
    "meses_cliente": rng.integers(1, 120, n).astype(float),
    "tarifa": rng.choice(["fija", "nocturna", "variable"], n, p=[0.5, 0.2, 0.3]),
    "provincia": rng.choice(["Madrid", "Málaga", "Sevilla", "Granada", "Valencia"], n),
    "llamadas_queja": rng.poisson(1.0, n).astype(float),
})
# La "verdad" que el modelo debe descubrir
riesgo = (0.03 * (df["factura_mensual"] - 70) - 0.025 * df["meses_cliente"]
          + 0.8 * df["llamadas_queja"] + 0.9 * (df["tarifa"] == "variable") - 0.5)
df["baja"] = (riesgo + rng.normal(0, 1, n) > 0).astype(int)

# Metemos huecos al azar, como en un Excel real
for col in ["edad", "factura_mensual", "tarifa", "llamadas_queja"]:
    df.loc[rng.random(n) < 0.08, col] = np.nan

print("Primeras filas:")
print(df.head(), "\n")
print("Huecos por columna:")
print(df.isna().sum(), "\n")


# ==============================================================================
#  PASO 3 · PREPARAR: separar X / y y train / test
# ==============================================================================
X = df.drop(columns="baja")
y = df["baja"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)

columnas_numericas = ["edad", "factura_mensual", "meses_cliente", "llamadas_queja"]
columnas_texto = ["tarifa", "provincia"]


# ==============================================================================
#  PASO 4 · CREAR EL PIPELINE          ★ ESPECÍFICO
# ==============================================================================
prepara_numeros = Pipeline([
    ("rellenar", SimpleImputer(strategy="median")),          # hueco -> mediana
    ("escalar", StandardScaler()),
])
prepara_texto = Pipeline([
    ("rellenar", SimpleImputer(strategy="most_frequent")),   # hueco -> lo más común
    ("onehot", OneHotEncoder(handle_unknown="ignore")),      # texto -> columnas 0/1
])
preparacion = ColumnTransformer([
    ("num", prepara_numeros, columnas_numericas),
    ("txt", prepara_texto, columnas_texto),
])

modelo = Pipeline([
    ("preparar", preparacion),
    ("modelo", LogisticRegression(max_iter=1000)),
])


# ==============================================================================
#  PASO 5 · ENTRENAR (¡con datos sucios directamente!)
# ==============================================================================
modelo.fit(X_train, y_train)


# ==============================================================================
#  PASO 6 · PREDECIR UN CLIENTE NUEVO (con un hueco y todo)
# ==============================================================================
nuevo = pd.DataFrame([{"edad": np.nan, "factura_mensual": 130, "meses_cliente": 3,
                       "tarifa": "variable", "provincia": "Málaga", "llamadas_queja": 4}])
prob = modelo.predict_proba(nuevo)[0, 1]
print(f"Cliente nuevo (factura alta, 3 meses, 4 quejas): probabilidad de baja {prob * 100:.0f} %")


# ==============================================================================
#  PASO 7 · EVALUAR (y probar otro modelo cambiando solo una pieza)
# ==============================================================================
pred = modelo.predict(X_test)
print(f"\nRegresión logística -> accuracy {accuracy_score(y_test, pred):.2f}   F1 {f1_score(y_test, pred):.2f}")

modelo.set_params(modelo=RandomForestClassifier(n_estimators=200, random_state=0))
cv_rf = cross_val_score(modelo, X, y, cv=5, scoring="f1")
modelo.set_params(modelo=LogisticRegression(max_iter=1000))
cv_lr = cross_val_score(modelo, X, y, cv=5, scoring="f1")
print(f"Validación cruzada (F1): logística {cv_lr.mean():.2f} ± {cv_lr.std():.2f}  ·  "
      f"random forest {cv_rf.mean():.2f} ± {cv_rf.std():.2f}")

modelo.fit(X_train, y_train)
nombres = modelo.named_steps["preparar"].get_feature_names_out()
coefs = modelo.named_steps["modelo"].coef_[0]
print("\nColumnas que crea el pipeline y su peso en la decisión:")
for nom, c in sorted(zip(nombres, coefs), key=lambda t: -abs(t[1])):
    print(f"   {nom:<28} {c:+.2f}")


# ==============================================================================
#  PASO 8 · VISUALIZAR
# ==============================================================================
orden = np.argsort(coefs)
plt.figure(figsize=(9, 6))
plt.barh(np.array(nombres)[orden], coefs[orden],
         color=["tab:green" if c < 0 else "tab:red" for c in coefs[orden]])
plt.axvline(0, color="k")
plt.title("¿Qué empuja a darse de baja? (rojo = más baja, verde = menos)")
plt.tight_layout()
plt.show()
