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
#
#  (Este programa no dibuja ningún gráfico, por eso no genera .txt de explicación.)
# ==============================================================================


# ==============================================================================
#  PASO 1 · IMPORTAR LIBRERÍAS
# ==============================================================================
import os                                         # para trabajar con rutas de archivos
import numpy as np                                # cálculos con números
from sklearn.model_selection import train_test_split  # separar entrenamiento y prueba
from sklearn.metrics import accuracy_score        # % de aciertos
from sklearn.preprocessing import StandardScaler  # escalador
from sklearn.svm import SVC                       # modelo SVM

# ★ ESPECÍFICO DE ESTE EJEMPLO
from sklearn.pipeline import Pipeline             # cadena de pasos
import joblib                       # viene instalado con scikit-learn; sirve para guardar/cargar objetos de Python en archivos

# El archivo se guarda en la misma carpeta que este programa
CARPETA = os.path.dirname(os.path.abspath(__file__))  # __file__ = ruta de este .py; dirname = su carpeta
ARCHIVO_MODELO = os.path.join(CARPETA, "modelo_riego.joblib")  # une carpeta + nombre de archivo de forma correcta


# ##############################################################################
#  PARTE A · ENTRENAR Y GUARDAR
# ##############################################################################

# ==============================================================================
#  PASO 2 · DATOS (la planta de los ejemplos 08 a 12)
# ==============================================================================
np.random.seed(42)                                # semilla: siempre los mismos datos
humedad = np.random.uniform(0, 100, 400)          # humedad del suelo (%)
temperatura = np.random.uniform(10, 40, 400)      # temperatura (°C)
regar = (humedad < 15 + 60 * np.sin((temperatura - 10) / 30 * np.pi)).astype(int)  # regla oculta con frontera curva
errores = np.random.rand(400) < 0.03              # 3 % de ruido
regar[errores] = 1 - regar[errores]               # invertimos esos casos
X = np.column_stack([humedad, temperatura])       # tabla 400 x 2
y = regar                                         # respuestas (0/1)


# ==============================================================================
#  PASO 3 · SEPARAR (★ NO escalamos a mano: lo hará el Pipeline)
# ==============================================================================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)  # 75 % / 25 %


# ==============================================================================
#  PASO 4 · CREAR EL PIPELINE              ★ ESPECÍFICO DE ESTE EJEMPLO
#  Cada paso tiene un nombre y un objeto.
# ==============================================================================
pipeline = Pipeline([                             # lista de pasos (nombre, objeto) que se ejecutan en orden
    ("escalador", StandardScaler()),              # paso 1: escalar
    ("modelo", SVC(kernel="rbf", C=1.0)),         # paso 2: SVM con frontera curva
])                                                # fin del pipeline


# ==============================================================================
#  PASO 5 · ENTRENAR (el pipeline escala y entrena de una vez)
# ==============================================================================
pipeline.fit(X_train, y_train)                    # escala los datos y entrena el SVM
acierto = accuracy_score(y_test, pipeline.predict(X_test))  # al predecir, también escala automáticamente
print(f"PARTE A: modelo entrenado. Acierta el {acierto * 100:.1f}%")  # resultado


# ==============================================================================
#  PASO 6 · GUARDAR EN UN ARCHIVO          ★ ESPECÍFICO DE ESTE EJEMPLO
# ==============================================================================
joblib.dump(pipeline, ARCHIVO_MODELO)             # guarda todo el pipeline (escalador + modelo) en el archivo
tamano = os.path.getsize(ARCHIVO_MODELO) / 1024   # tamaño del archivo en bytes / 1024 = kilobytes
print(f"Modelo guardado en: {ARCHIVO_MODELO}")    # dónde se guardó
print(f"Tamaño del archivo: {tamano:.1f} KB")     # cuánto ocupa

del pipeline        # lo borramos de la memoria para demostrar que se carga del archivo


# ##############################################################################
#  PARTE B · CARGAR Y USAR
#  (Esto normalmente estaría en OTRO programa. Lo copias tal cual.)
# ##############################################################################

# ==============================================================================
#  PASO 7 · CARGAR EL MODELO
# ==============================================================================
modelo_cargado = joblib.load(ARCHIVO_MODELO)      # lee el archivo y reconstruye el pipeline entrenado
print(f"\nPARTE B: modelo cargado del archivo. Pasos: {list(modelo_cargado.named_steps)}")  # nombres de sus pasos


# ==============================================================================
#  PASO 8 · USARLO CON DATOS NUEVOS
#  Le pasamos los datos TAL CUAL (sin escalar): el pipeline lo hace solo.
# ==============================================================================
lecturas_sensor = [                               # tres lecturas nuevas: [humedad, temperatura]
    [12, 25],     # tierra muy seca, 25°               -> debería REGAR
    [85, 15],     # tierra muy húmeda y fresco         -> no hace falta
    [40, 39],     # algo seca, pero calor extremo      -> mejor esperar a la noche
]                                                 # fin de la lista
respuestas = modelo_cargado.predict(lecturas_sensor)  # predicción para las tres
print("\nLecturas nuevas del sensor:")            # título
for (h, t), r in zip(lecturas_sensor, respuestas):  # (h, t) separa humedad y temperatura; r = respuesta
    accion = "💧 REGAR" if r == 1 else "   no regar"  # traducimos 1/0 a texto
    print(f"   Humedad {h:3d}%, {t}°  ->  {accion}")  # resultado

print("\nIDEA: un programa que lea los datos de tu ESP01 cada 10 minutos,")  # idea de uso real
print("      haga modelo_cargado.predict(...) y encienda la bomba de riego.")  # continuación
