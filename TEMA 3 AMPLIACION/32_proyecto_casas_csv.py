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
import os                                       # para abrir el .txt con la explicación del gráfico
from pathlib import Path                        # rutas de archivos de forma cómoda (Path / "carpeta")
import joblib                                   # guardar y cargar el modelo
import numpy as np                              # cálculos con números
import pandas as pd                             # tablas de datos y lectura de CSV
import matplotlib.pyplot as plt                 # gráficos
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, KFold  # separar, validar y buscar ajustes
from sklearn.compose import ColumnTransformer   # preparación distinta para números y texto
from sklearn.pipeline import Pipeline           # encadenar pasos
from sklearn.impute import SimpleImputer        # rellenar huecos
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # texto -> 0/1 y escalado
from sklearn.metrics import mean_absolute_error, r2_score  # métricas de regresión
from sklearn.dummy import DummyRegressor        # modelo "tonto" (predice siempre la media)
from sklearn.linear_model import Ridge          # regresión lineal regularizada
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor  # modelos de árboles


# ==============================================================================
#  PASO 2 · CARGAR Y EXPLORAR LOS DATOS
# ==============================================================================
CARPETA = Path(__file__).resolve().parent       # carpeta donde está este .py
RUTA_CSV = CARPETA.parent / "RETOS" / "CASAS DE PRUEBAS.csv"  # sube una carpeta y entra en RETOS
df = pd.read_csv(RUTA_CSV, sep=";", encoding="utf-8-sig")  # lee el CSV (separado por ";" y con la codificación que usa Excel)

print(f"Archivo: {RUTA_CSV.name}  ->  {df.shape[0]} casas y {df.shape[1]} columnas\n")  # tamaño
print(df.head(3).T, "\n")                       # 3 primeras casas, traspuestas (.T) para que se lean mejor
print("Tipos de columna:")                      # título
print(df.dtypes.value_counts(), "\n")           # cuántas columnas hay de cada tipo
print("Resumen de los números:")                # título
print(df[["metros_cuadrados", "habitaciones", "banos", "precio"]].describe().round(0), "\n")  # media, mínimo, máximo... de 4 columnas
print("Precio medio por ciudad:")               # título
print(df.groupby("ciudad")["precio"].mean().sort_values(ascending=False).round(0), "\n")  # agrupa por ciudad y calcula la media del precio


# ==============================================================================
#  PASO 3 · ELEGIR COLUMNAS Y SEPARAR       ★ ¡cuidado con la fuga de datos!
# ==============================================================================
objetivo = "precio"                             # columna a predecir
prohibidas = ["id", "precio", "precio_m2", "variacion_precio_pct"]   # trampa o inútiles
X = df.drop(columns=prohibidas)                 # todas las columnas menos las prohibidas
y = df[objetivo]                                # el precio

numericas = X.select_dtypes(include="number").columns.tolist()  # nombres de las columnas numéricas
texto = X.select_dtypes(exclude="number").columns.tolist()      # nombres de las columnas de texto
print(f"Columnas numéricas: {numericas}")       # las mostramos
print(f"Columnas de texto : {texto}\n")         # las mostramos

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)  # 80 % / 20 %


# ==============================================================================
#  PASO 4 · PIPELINE DE PREPARACIÓN + MODELO
# ==============================================================================
preparacion = ColumnTransformer([               # cada tipo de columna con su preparación
    ("num", Pipeline([("rellenar", SimpleImputer(strategy="median")),   # números: hueco -> mediana...
                      ("escalar", StandardScaler())]), numericas),       # ...y escalar
    ("txt", Pipeline([("rellenar", SimpleImputer(strategy="most_frequent")),  # texto: hueco -> lo más común...
                      ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), texto),  # ...y pasar a columnas 0/1
])                                              # fin

candidatos = {                                  # modelos que van a competir
    "Tonto (la media)": DummyRegressor(),       # referencia: siempre la media
    "Ridge": Ridge(alpha=1.0),                  # lineal
    "Random Forest": RandomForestRegressor(n_estimators=300, random_state=0, n_jobs=-1),  # bosque
    "HistGradientBoosting": HistGradientBoostingRegressor(random_state=0),  # boosting
}                                               # fin


# ==============================================================================
#  PASO 5 · COMPARAR MODELOS CON VALIDACIÓN CRUZADA
# ==============================================================================
cv = KFold(n_splits=5, shuffle=True, random_state=0)  # 5 trozos, barajados
print("Comparando modelos (MAE = euros de error medio, validación cruzada de 5):")  # título
resultados = {}                                 # nombre -> 5 errores
for nombre, m in candidatos.items():            # para cada candidato...
    pipe = Pipeline([("preparar", preparacion), ("modelo", m)])  # ...preparación + modelo
    mae = -cross_val_score(pipe, X_train, y_train, cv=cv, scoring="neg_mean_absolute_error")  # 5 errores (el "-" los pone en positivo)
    resultados[nombre] = mae                    # guardamos
    print(f"   {nombre:<22} {mae.mean():>10,.0f} € ± {mae.std():,.0f}")  # media ± desviación

mejor_nombre = min((n for n in resultados if n != "Tonto (la media)"), key=lambda n: resultados[n].mean())  # el de menor error (sin contar el tonto)
print(f"\nGana: {mejor_nombre}")                 # anunciamos el ganador


# ==============================================================================
#  PASO 6 · AJUSTAR EL GANADOR CON GRIDSEARCH
# ==============================================================================
rejillas = {                                    # opciones a probar según el ganador ("modelo__" = parámetro del paso "modelo")
    "Ridge": {"modelo__alpha": [0.1, 1, 10, 100]},
    "Random Forest": {"modelo__n_estimators": [200, 400], "modelo__max_depth": [None, 10, 20],
                      "modelo__min_samples_leaf": [1, 3]},
    "HistGradientBoosting": {"modelo__learning_rate": [0.03, 0.1], "modelo__max_leaf_nodes": [15, 31],
                             "modelo__max_iter": [200, 500]},
}                                               # fin
pipe = Pipeline([("preparar", preparacion), ("modelo", candidatos[mejor_nombre])])  # pipeline con el ganador
busqueda = GridSearchCV(pipe, rejillas[mejor_nombre], cv=cv, scoring="neg_mean_absolute_error", n_jobs=-1)  # buscador
busqueda.fit(X_train, y_train)                  # prueba todas las combinaciones
print(f"Mejores ajustes: {busqueda.best_params_}")  # combinación ganadora
modelo = busqueda.best_estimator_               # modelo ya entrenado con esos ajustes


# ==============================================================================
#  PASO 7 · EVALUAR CON DATOS QUE NUNCA HA VISTO
# ==============================================================================
pred = modelo.predict(X_test)                   # predicciones para las casas reservadas
mae = mean_absolute_error(y_test, pred)         # error medio en euros
print(f"\nEn el examen final (20 % de casas reservadas):")  # título
print(f"   se equivoca de media {mae:,.0f} €  ({mae / y_test.mean() * 100:.0f} % del precio medio)")  # error absoluto y relativo
print(f"   R² = {r2_score(y_test, pred):.2f}")  # nota R²

ruta_modelo = CARPETA / "modelo_casas.joblib"   # dónde guardar el modelo
joblib.dump(modelo, ruta_modelo)                # lo guardamos
print(f"\nModelo guardado en {ruta_modelo.name}")  # aviso

cargado = joblib.load(ruta_modelo)              # lo cargamos (como haría otro programa)
casa_nueva = X_test.iloc[[0]].copy()            # copiamos una casa de prueba como plantilla
casa_nueva[["metros_cuadrados", "habitaciones", "banos"]] = [110, 3, 2]  # y le cambiamos algunos datos
print("Casa nueva:", casa_nueva[["ciudad", "barrio", "tipo", "metros_cuadrados", "estado"]].to_dict("records")[0])  # la mostramos como diccionario
print(f"Precio estimado: {cargado.predict(casa_nueva)[0]:,.0f} €")  # predicción


# ==============================================================================
#  PASO 8 · VISUALIZAR
# ==============================================================================
fig, ejes = plt.subplots(1, 3, figsize=(18, 5)) # tres gráficos en fila

ejes[0].scatter(y_test, pred, alpha=0.6)        # real (X) frente a predicho (Y)
lim = [min(y_test.min(), pred.min()), max(y_test.max(), pred.max())]  # mínimo y máximo para la diagonal
ejes[0].plot(lim, lim, "r--", label="predicción perfecta")  # diagonal roja
ejes[0].set_xlabel("precio real (€)")           # eje horizontal
ejes[0].set_ylabel("precio predicho (€)")       # eje vertical
ejes[0].set_title("Real vs predicho")           # título
ejes[0].legend()                                # leyenda

ejes[1].hist(pred - y_test, bins=25)            # histograma de los errores en 25 barras
ejes[1].axvline(0, color="r")                   # línea vertical roja en el 0 (error nulo)
ejes[1].set_title("Errores (residuos): mejor si se agrupan en el 0")  # título
ejes[1].set_xlabel("predicho − real (€)")       # eje horizontal

ejes[2].boxplot([r for r in resultados.values()], tick_labels=list(resultados.keys()))  # diagrama de cajas con los 5 errores de cada modelo
ejes[2].set_title("Comparativa de modelos (MAE, menos es mejor)")  # título
ejes[2].tick_params(axis="x", rotation=20)      # gira 20° los nombres del eje horizontal

plt.tight_layout()                              # ajusta márgenes


# ==============================================================================
#  EXPLICACIÓN DEL GRÁFICO EN UN .TXT  (se crea y se abre al ejecutar)
# ==============================================================================
tabla = "".join(f"- {n:<22} {r.mean():>10,.0f} € de error medio\n" for n, r in resultados.items())  # una línea por modelo
explicacion = f"""EXPLICACIÓN DEL GRÁFICO · 32 PROYECTO COMPLETO: PRECIO DE CASAS
===============================================================

La ventana tiene TRES gráficos.

GRÁFICO 1: REAL VS PREDICHO
- Eje horizontal: el precio REAL de cada casa del examen final (el 20 % reservado).
- Eje vertical: el precio que PREDIJO el modelo.
- Cada punto es una casa. La línea ROJA discontinua es la predicción perfecta.
    Punto por ENCIMA de la diagonal -> el modelo la valora de MÁS.
    Punto por DEBAJO -> la valora de MENOS.
- Cuanto más pegados a la diagonal, mejor. Es normal que las casas más caras se separen
  más (un 10 % de error en una casa de 800.000 € son muchos más euros que en una de 100.000 €).

GRÁFICO 2: HISTOGRAMA DE LOS ERRORES (RESIDUOS)
- Eje horizontal: el error de cada casa = predicho - real (€).
    Negativo = se quedó corto.  Positivo = se pasó.
- Eje vertical: cuántas casas tienen un error en ese rango (altura de cada barra).
- La línea ROJA vertical es el 0 (error nulo).
- Lo ideal: una "campana" estrecha y centrada en el 0. Si estuviera desplazada a un lado,
  el modelo se equivocaría siempre hacia arriba o siempre hacia abajo.

GRÁFICO 3: COMPARATIVA DE MODELOS (DIAGRAMA DE CAJAS)
- Cada "caja" es un modelo. Recoge los 5 errores medios (MAE) que sacó en las 5 vueltas
  de la validación cruzada.
- Eje vertical: el error medio en euros. MÁS ABAJO = MEJOR.
- La raya del medio de cada caja es la mediana; la caja va del 25 % al 75 % de las notas;
  los "bigotes" llegan a los valores extremos. Una caja estrecha = resultado estable.
- El modelo "Tonto (la media)" es la referencia: cualquier modelo útil debe quedar muy por
  debajo de él.

RESULTADOS DE ESTA EJECUCIÓN
{tabla}- Ganador: {mejor_nombre}, ajustado con GridSearch: {busqueda.best_params_}
- Examen final: se equivoca de media {mae:,.0f} € ({mae / y_test.mean() * 100:.0f} % del precio medio); R² = {r2_score(y_test, pred):.2f}
"""                                             # texto con la explicación
ruta_txt = os.path.splitext(os.path.abspath(__file__))[0] + "_explicacion.txt"  # misma carpeta y nombre que este .py + _explicacion.txt
with open(ruta_txt, "w", encoding="utf-8") as archivo:  # crea el .txt
    archivo.write(explicacion)                  # escribe la explicación
print(f"\nExplicación del gráfico guardada en: {ruta_txt}")  # avisamos de dónde está
os.startfile(ruta_txt)                          # abre el .txt en el Bloc de notas (Windows)

plt.show()                                      # muestra el gráfico
