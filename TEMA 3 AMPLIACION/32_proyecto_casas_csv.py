# ==============================================================================
#  EJEMPLO 32 · PROYECTO COMPLETO: PRECIO DE CASAS CON TU PROPIO CSV
#  Familia: PROYECTO (todo lo aprendido junto)
# ------------------------------------------------------------------------------
#  ¿QUÉ HACE?
#    Usa el CSV que generaste en RETOS/  ("CASAS DE PRUEBAS.csv", creado con
#    generador_csv_casas.py) y construye un modelo que predice el PRECIO de
#    una vivienda. Es el mismo proceso que seguirías en un trabajo real:
#
#      1. Cargar y EXPLORAR los datos (pandas)
#      2. Decidir qué columnas usar (¡y cuáles NO, por hacer trampa!)
#      3. Preparar: números + texto con un Pipeline (ejemplo 28)
#      4. Comparar varios modelos con validación cruzada (ejemplo 19)
#      5. Ajustar el mejor con GridSearch (ejemplo 20)
#      6. Evaluar con datos que nunca ha visto
#      7. Guardar el modelo (ejemplo 22) y usarlo con una casa nueva
#
#  ★ LO ESPECIAL: FUGA DE DATOS (data leakage)
#    El CSV tiene "precio_m2" y "variacion_precio_pct". ¡Se calculan A PARTIR
#    del precio! Si se los damos al modelo, acertaría casi al 100 %… pero
#    en la vida real no los tendrías antes de saber el precio. Los quitamos.
#
#  Si cambias el CSV (vuelve a ejecutar generador_csv_casas.py), este
#  programa funciona igual con los datos nuevos.
# ==============================================================================


# ==============================================================================
#  PASO 1 · IMPORTAR LIBRERÍAS
# ==============================================================================
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, KFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor


# ==============================================================================
#  PASO 2 · CARGAR Y EXPLORAR LOS DATOS
# ==============================================================================
CARPETA = Path(__file__).resolve().parent
RUTA_CSV = CARPETA.parent / "RETOS" / "CASAS DE PRUEBAS.csv"
df = pd.read_csv(RUTA_CSV, sep=";", encoding="utf-8-sig")

print(f"Archivo: {RUTA_CSV.name}  ->  {df.shape[0]} casas y {df.shape[1]} columnas\n")
print(df.head(3).T, "\n")
print("Tipos de columna:")
print(df.dtypes.value_counts(), "\n")
print("Resumen de los números:")
print(df[["metros_cuadrados", "habitaciones", "banos", "precio"]].describe().round(0), "\n")
print("Precio medio por ciudad:")
print(df.groupby("ciudad")["precio"].mean().sort_values(ascending=False).round(0), "\n")


# ==============================================================================
#  PASO 3 · ELEGIR COLUMNAS Y SEPARAR       ★ ¡cuidado con la fuga de datos!
# ==============================================================================
objetivo = "precio"
prohibidas = ["id", "precio", "precio_m2", "variacion_precio_pct"]   # trampa o inútiles
X = df.drop(columns=prohibidas)
y = df[objetivo]

numericas = X.select_dtypes(include="number").columns.tolist()
texto = X.select_dtypes(exclude="number").columns.tolist()
print(f"Columnas numéricas: {numericas}")
print(f"Columnas de texto : {texto}\n")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


# ==============================================================================
#  PASO 4 · PIPELINE DE PREPARACIÓN + MODELO
# ==============================================================================
preparacion = ColumnTransformer([
    ("num", Pipeline([("rellenar", SimpleImputer(strategy="median")),
                      ("escalar", StandardScaler())]), numericas),
    ("txt", Pipeline([("rellenar", SimpleImputer(strategy="most_frequent")),
                      ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), texto),
])

candidatos = {
    "Tonto (la media)": DummyRegressor(),
    "Ridge": Ridge(alpha=1.0),
    "Random Forest": RandomForestRegressor(n_estimators=300, random_state=0, n_jobs=-1),
    "HistGradientBoosting": HistGradientBoostingRegressor(random_state=0),
}


# ==============================================================================
#  PASO 5 · COMPARAR MODELOS CON VALIDACIÓN CRUZADA
# ==============================================================================
cv = KFold(n_splits=5, shuffle=True, random_state=0)
print("Comparando modelos (MAE = euros de error medio, validación cruzada de 5):")
resultados = {}
for nombre, m in candidatos.items():
    pipe = Pipeline([("preparar", preparacion), ("modelo", m)])
    mae = -cross_val_score(pipe, X_train, y_train, cv=cv, scoring="neg_mean_absolute_error")
    resultados[nombre] = mae
    print(f"   {nombre:<22} {mae.mean():>10,.0f} € ± {mae.std():,.0f}")

mejor_nombre = min((n for n in resultados if n != "Tonto (la media)"), key=lambda n: resultados[n].mean())
print(f"\nGana: {mejor_nombre}")


# ==============================================================================
#  PASO 6 · AJUSTAR EL GANADOR CON GRIDSEARCH
# ==============================================================================
rejillas = {
    "Ridge": {"modelo__alpha": [0.1, 1, 10, 100]},
    "Random Forest": {"modelo__n_estimators": [200, 400], "modelo__max_depth": [None, 10, 20],
                      "modelo__min_samples_leaf": [1, 3]},
    "HistGradientBoosting": {"modelo__learning_rate": [0.03, 0.1], "modelo__max_leaf_nodes": [15, 31],
                             "modelo__max_iter": [200, 500]},
}
pipe = Pipeline([("preparar", preparacion), ("modelo", candidatos[mejor_nombre])])
busqueda = GridSearchCV(pipe, rejillas[mejor_nombre], cv=cv, scoring="neg_mean_absolute_error", n_jobs=-1)
busqueda.fit(X_train, y_train)
print(f"Mejores ajustes: {busqueda.best_params_}")
modelo = busqueda.best_estimator_


# ==============================================================================
#  PASO 7 · EVALUAR CON DATOS QUE NUNCA HA VISTO
# ==============================================================================
pred = modelo.predict(X_test)
mae = mean_absolute_error(y_test, pred)
print(f"\nEn el examen final (20 % de casas reservadas):")
print(f"   se equivoca de media {mae:,.0f} €  ({mae / y_test.mean() * 100:.0f} % del precio medio)")
print(f"   R² = {r2_score(y_test, pred):.2f}")

ruta_modelo = CARPETA / "modelo_casas.joblib"
joblib.dump(modelo, ruta_modelo)
print(f"\nModelo guardado en {ruta_modelo.name}")

cargado = joblib.load(ruta_modelo)
casa_nueva = X_test.iloc[[0]].copy()
casa_nueva[["metros_cuadrados", "habitaciones", "banos"]] = [110, 3, 2]
print("Casa nueva:", casa_nueva[["ciudad", "barrio", "tipo", "metros_cuadrados", "estado"]].to_dict("records")[0])
print(f"Precio estimado: {cargado.predict(casa_nueva)[0]:,.0f} €")


# ==============================================================================
#  PASO 8 · VISUALIZAR
# ==============================================================================
fig, ejes = plt.subplots(1, 3, figsize=(18, 5))

ejes[0].scatter(y_test, pred, alpha=0.6)
lim = [min(y_test.min(), pred.min()), max(y_test.max(), pred.max())]
ejes[0].plot(lim, lim, "r--", label="predicción perfecta")
ejes[0].set_xlabel("precio real (€)")
ejes[0].set_ylabel("precio predicho (€)")
ejes[0].set_title("Real vs predicho")
ejes[0].legend()

ejes[1].hist(pred - y_test, bins=25)
ejes[1].axvline(0, color="r")
ejes[1].set_title("Errores (residuos): mejor si se agrupan en el 0")
ejes[1].set_xlabel("predicho − real (€)")

ejes[2].boxplot([r for r in resultados.values()], tick_labels=list(resultados.keys()))
ejes[2].set_title("Comparativa de modelos (MAE, menos es mejor)")
ejes[2].tick_params(axis="x", rotation=20)

plt.tight_layout()
plt.show()
