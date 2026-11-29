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
import os                                       # para crear y abrir el .txt con la explicación del gráfico
import numpy as np                              # cálculos con números
import pandas as pd                             # tablas de datos
import matplotlib.pyplot as plt                 # gráficos
from sklearn.model_selection import train_test_split, cross_val_score  # separar datos y validación cruzada
from sklearn.metrics import accuracy_score, f1_score  # métricas

# ★ ESPECÍFICO: las piezas de la cadena de montaje
from sklearn.compose import ColumnTransformer   # aplica transformaciones distintas a columnas distintas
from sklearn.pipeline import Pipeline           # encadena pasos
from sklearn.impute import SimpleImputer        # rellena huecos
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # texto -> 0/1 y escalado
from sklearn.ensemble import RandomForestClassifier  # bosque aleatorio (para comparar)
from sklearn.linear_model import LogisticRegression  # regresión logística


# ==============================================================================
#  PASO 2 · CONSEGUIR LOS DATOS (inventados, pero con huecos y texto)
# ==============================================================================
rng = np.random.default_rng(5)                  # generador aleatorio con semilla 5
n = 1000                                        # número de clientes
df = pd.DataFrame({                             # tabla de clientes
    "edad": rng.integers(18, 85, n).astype(float),  # edad (float para poder meter huecos NaN)
    "factura_mensual": rng.normal(70, 25, n).clip(15, 200).round(2),  # factura ~70 € (entre 15 y 200)
    "meses_cliente": rng.integers(1, 120, n).astype(float),  # antigüedad como cliente
    "tarifa": rng.choice(["fija", "nocturna", "variable"], n, p=[0.5, 0.2, 0.3]),  # tarifa con probabilidades 50/20/30 %
    "provincia": rng.choice(["Madrid", "Málaga", "Sevilla", "Granada", "Valencia"], n),  # provincia al azar
    "llamadas_queja": rng.poisson(1.0, n).astype(float),  # nº de quejas (distribución de Poisson, media 1)
})                                              # fin de la tabla
# La "verdad" que el modelo debe descubrir
riesgo = (0.03 * (df["factura_mensual"] - 70) - 0.025 * df["meses_cliente"]  # factura alta sube el riesgo; antigüedad lo baja
          + 0.8 * df["llamadas_queja"] + 0.9 * (df["tarifa"] == "variable") - 0.5)  # quejas y tarifa variable lo suben
df["baja"] = (riesgo + rng.normal(0, 1, n) > 0).astype(int)  # se da de baja si riesgo + ruido > 0

# Metemos huecos al azar, como en un Excel real
for col in ["edad", "factura_mensual", "tarifa", "llamadas_queja"]:  # en estas columnas...
    df.loc[rng.random(n) < 0.08, col] = np.nan  # ...un 8 % de las filas se quedan vacías

print("Primeras filas:")                        # título
print(df.head(), "\n")                          # 5 primeras filas
print("Huecos por columna:")                    # título
print(df.isna().sum(), "\n")                    # cuántos NaN hay en cada columna


# ==============================================================================
#  PASO 3 · PREPARAR: separar X / y y train / test
# ==============================================================================
X = df.drop(columns="baja")                     # todas las columnas menos "baja"
y = df["baja"]                                  # lo que queremos predecir
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)  # 75 % / 25 %

columnas_numericas = ["edad", "factura_mensual", "meses_cliente", "llamadas_queja"]  # columnas de números
columnas_texto = ["tarifa", "provincia"]        # columnas de texto


# ==============================================================================
#  PASO 4 · CREAR EL PIPELINE          ★ ESPECÍFICO
# ==============================================================================
prepara_numeros = Pipeline([                    # cadena para las columnas numéricas
    ("rellenar", SimpleImputer(strategy="median")),          # hueco -> mediana
    ("escalar", StandardScaler()),                           # escalar
])                                              # fin
prepara_texto = Pipeline([                      # cadena para las columnas de texto
    ("rellenar", SimpleImputer(strategy="most_frequent")),   # hueco -> lo más común
    ("onehot", OneHotEncoder(handle_unknown="ignore")),      # texto -> columnas 0/1 (ignora valores nuevos que no vio al entrenar)
])                                              # fin
preparacion = ColumnTransformer([               # aplica cada cadena a sus columnas
    ("num", prepara_numeros, columnas_numericas),  # números -> prepara_numeros
    ("txt", prepara_texto, columnas_texto),        # texto -> prepara_texto
])                                              # fin

modelo = Pipeline([                             # cadena completa
    ("preparar", preparacion),                  # paso 1: preparar los datos
    ("modelo", LogisticRegression(max_iter=1000)),  # paso 2: regresión logística (hasta 1000 iteraciones)
])                                              # fin


# ==============================================================================
#  PASO 5 · ENTRENAR (¡con datos sucios directamente!)
# ==============================================================================
modelo.fit(X_train, y_train)                    # rellena, codifica, escala y entrena en una sola llamada


# ==============================================================================
#  PASO 6 · PREDECIR UN CLIENTE NUEVO (con un hueco y todo)
# ==============================================================================
nuevo = pd.DataFrame([{"edad": np.nan, "factura_mensual": 130, "meses_cliente": 3,  # cliente sin edad conocida...
                       "tarifa": "variable", "provincia": "Málaga", "llamadas_queja": 4}])  # ...con factura alta y 4 quejas
prob = modelo.predict_proba(nuevo)[0, 1]        # probabilidad de baja
print(f"Cliente nuevo (factura alta, 3 meses, 4 quejas): probabilidad de baja {prob * 100:.0f} %")  # resultado


# ==============================================================================
#  PASO 7 · EVALUAR (y probar otro modelo cambiando solo una pieza)
# ==============================================================================
pred = modelo.predict(X_test)                   # predicciones para los clientes de prueba
print(f"\nRegresión logística -> accuracy {accuracy_score(y_test, pred):.2f}   F1 {f1_score(y_test, pred):.2f}")  # métricas

modelo.set_params(modelo=RandomForestClassifier(n_estimators=200, random_state=0))  # cambiamos SOLO el paso "modelo" por un bosque
cv_rf = cross_val_score(modelo, X, y, cv=5, scoring="f1")  # validación cruzada con el bosque
modelo.set_params(modelo=LogisticRegression(max_iter=1000))  # volvemos a la logística
cv_lr = cross_val_score(modelo, X, y, cv=5, scoring="f1")  # validación cruzada con la logística
print(f"Validación cruzada (F1): logística {cv_lr.mean():.2f} ± {cv_lr.std():.2f}  ·  "
      f"random forest {cv_rf.mean():.2f} ± {cv_rf.std():.2f}")  # comparación

modelo.fit(X_train, y_train)                    # reentrenamos la logística para ver sus pesos
nombres = modelo.named_steps["preparar"].get_feature_names_out()  # nombres de las columnas que genera la preparación
coefs = modelo.named_steps["modelo"].coef_[0]   # peso de cada columna en la logística
print("\nColumnas que crea el pipeline y su peso en la decisión:")  # título
for nom, c in sorted(zip(nombres, coefs), key=lambda t: -abs(t[1])):  # ordenadas por tamaño del peso (sin signo)
    print(f"   {nom:<28} {c:+.2f}")             # nombre y peso con signo


# ==============================================================================
#  PASO 8 · VISUALIZAR
# ==============================================================================
orden = np.argsort(coefs)                       # posiciones ordenadas de menor a mayor peso
plt.figure(figsize=(9, 6))                      # ventana de 9 x 6
plt.barh(np.array(nombres)[orden], coefs[orden],  # barras horizontales: una por columna
         color=["tab:green" if c < 0 else "tab:red" for c in coefs[orden]])  # verde si el peso es negativo, rojo si es positivo
plt.axvline(0, color="k")                       # línea vertical en el 0
plt.title("¿Qué empuja a darse de baja? (rojo = más baja, verde = menos)")  # título
plt.tight_layout()                              # ajusta márgenes


# ==============================================================================
#  EXPLICACIÓN DEL GRÁFICO EN UN .TXT  (se crea y se abre al ejecutar)
# ==============================================================================
mas_baja = nombres[np.argmax(coefs)]            # columna que más empuja a darse de baja
menos_baja = nombres[np.argmin(coefs)]          # columna que más retiene
explicacion = f"""EXPLICACIÓN DEL GRÁFICO · 28 PIPELINE CON DATOS "SUCIOS"
=======================================================

¿QUÉ SE VE?
- Un gráfico de BARRAS HORIZONTALES. Cada barra es una COLUMNA que ha creado el pipeline
  a partir de los datos originales:
    num__edad, num__factura_mensual, ...  -> columnas numéricas (rellenadas y escaladas).
    txt__tarifa_fija, txt__tarifa_nocturna, txt__provincia_Málaga, ...  -> el OneHotEncoder
    ha convertido cada valor de texto en su propia columna de 0/1.
- Eje horizontal: el PESO (coeficiente) que la regresión logística da a cada columna.
    Barras ROJAS hacia la derecha (peso positivo): EMPUJAN a darse de baja.
    Barras VERDES hacia la izquierda (peso negativo): RETIENEN al cliente.
    La línea negra vertical es el 0: barras muy cortas casi no influyen.
- Como los números están escalados, se pueden comparar los tamaños de las barras entre sí.

¿CÓMO SE INTERPRETA?
- Deberían salir arriba en rojo las quejas, la factura alta y la tarifa variable (es la regla
  con la que se inventaron los datos).
- Los meses como cliente deberían salir en verde: los clientes antiguos se van menos.
- Las provincias y la edad tienen barras pequeñas porque en estos datos no influyen.

RESULTADOS DE ESTA EJECUCIÓN
- Lo que más empuja a darse de baja: {mas_baja}
- Lo que más retiene: {menos_baja}
- F1 en validación cruzada: logística {cv_lr.mean():.2f} | random forest {cv_rf.mean():.2f}
"""                                             # texto con la explicación
ruta_txt = os.path.splitext(os.path.abspath(__file__))[0] + "_explicacion.txt"  # misma carpeta y nombre que este .py + _explicacion.txt
with open(ruta_txt, "w", encoding="utf-8") as archivo:  # crea el .txt
    archivo.write(explicacion)                  # escribe la explicación
print(f"\nExplicación del gráfico guardada en: {ruta_txt}")  # avisamos de dónde está
os.startfile(ruta_txt)                          # abre el .txt en el Bloc de notas (Windows)

plt.show()                                      # muestra el gráfico
