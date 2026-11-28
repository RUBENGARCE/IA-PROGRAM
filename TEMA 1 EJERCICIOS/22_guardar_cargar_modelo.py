# ==============================================================================
#  EJEMPLO 22 · GUARDAR Y CARGAR UN MODELO (con Pipeline)
#  Tema práctico: ENTRENAR UNA VEZ, USAR SIEMPRE
# ------------------------------------------------------------------------------
#  ¿QUÉ HACE?
#    En los ejemplos anteriores, el modelo se entrena CADA VEZ que ejecutas
#    el programa y desaparece al cerrarlo. En la vida real:
#      1. Entrenas UNA vez (puede tardar mucho).
#      2. GUARDAS el modelo en un archivo (.joblib).
#      3. Otro programa lo CARGA y lo usa al instante
#         (por ejemplo, un programa que recibe los datos de tu ESP01).
#
#  ¿QUÉ ES UN PIPELINE?
#    Una "cadena de montaje" que junta varios pasos en uno:
#        datos -> [escalador] -> [modelo] -> respuesta
#    Así guardas TODO junto y no se te olvida escalar al usarlo.
#
#  ★ ESTE ARCHIVO TIENE DOS PARTES:
#    PARTE A: entrenar y guardar.
#    PARTE B: cargar y usar (como si fuera otro programa distinto).
# ==============================================================================


# ==============================================================================
#  PASO 1 · IMPORTAR LIBRERÍAS
# ==============================================================================
import os
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# ★ ESPECÍFICO DE ESTE EJEMPLO
from sklearn.pipeline import Pipeline
import joblib                       # viene instalado con scikit-learn

# El archivo se guarda en la misma carpeta que este programa
CARPETA = os.path.dirname(os.path.abspath(__file__))
ARCHIVO_MODELO = os.path.join(CARPETA, "modelo_riego.joblib")


# ##############################################################################
#  PARTE A · ENTRENAR Y GUARDAR
# ##############################################################################

# ==============================================================================
#  PASO 2 · DATOS (la planta de los ejemplos 08 a 12)
# ==============================================================================
np.random.seed(42)
humedad = np.random.uniform(0, 100, 400)
temperatura = np.random.uniform(10, 40, 400)
regar = (humedad < 15 + 60 * np.sin((temperatura - 10) / 30 * np.pi)).astype(int)
errores = np.random.rand(400) < 0.03
regar[errores] = 1 - regar[errores]
X = np.column_stack([humedad, temperatura])
y = regar


# ==============================================================================
#  PASO 3 · SEPARAR (★ NO escalamos a mano: lo hará el Pipeline)
# ==============================================================================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)


# ==============================================================================
#  PASO 4 · CREAR EL PIPELINE              ★ ESPECÍFICO DE ESTE EJEMPLO
#  Cada paso tiene un nombre y un objeto.
# ==============================================================================
pipeline = Pipeline([
    ("escalador", StandardScaler()),
    ("modelo", SVC(kernel="rbf", C=1.0)),
])


# ==============================================================================
#  PASO 5 · ENTRENAR (el pipeline escala y entrena de una vez)
# ==============================================================================
pipeline.fit(X_train, y_train)
acierto = accuracy_score(y_test, pipeline.predict(X_test))
print(f"PARTE A: modelo entrenado. Acierta el {acierto * 100:.1f}%")


# ==============================================================================
#  PASO 6 · GUARDAR EN UN ARCHIVO          ★ ESPECÍFICO DE ESTE EJEMPLO
# ==============================================================================
joblib.dump(pipeline, ARCHIVO_MODELO)
tamano = os.path.getsize(ARCHIVO_MODELO) / 1024
print(f"Modelo guardado en: {ARCHIVO_MODELO}")
print(f"Tamaño del archivo: {tamano:.1f} KB")

del pipeline        # lo borramos de la memoria para demostrar que se carga del archivo


# ##############################################################################
#  PARTE B · CARGAR Y USAR
#  (Esto normalmente estaría en OTRO programa. Lo copias tal cual.)
# ##############################################################################

# ==============================================================================
#  PASO 7 · CARGAR EL MODELO
# ==============================================================================
modelo_cargado = joblib.load(ARCHIVO_MODELO)
print(f"\nPARTE B: modelo cargado del archivo. Pasos: {list(modelo_cargado.named_steps)}")


# ==============================================================================
#  PASO 8 · USARLO CON DATOS NUEVOS
#  Le pasamos los datos TAL CUAL (sin escalar): el pipeline lo hace solo.
# ==============================================================================
lecturas_sensor = [
    [12, 25],     # tierra muy seca, 25°               -> debería REGAR
    [85, 15],     # tierra muy húmeda y fresco         -> no hace falta
    [40, 39],     # algo seca, pero calor extremo      -> mejor esperar a la noche
]
respuestas = modelo_cargado.predict(lecturas_sensor)
print("\nLecturas nuevas del sensor:")
for (h, t), r in zip(lecturas_sensor, respuestas):
    accion = "💧 REGAR" if r == 1 else "   no regar"
    print(f"   Humedad {h:3d}%, {t}°  ->  {accion}")

print("\nIDEA: un programa que lea los datos de tu ESP01 cada 10 minutos,")
print("      haga modelo_cargado.predict(...) y encienda la bomba de riego.")
