# ==============================================================================
#  EJEMPLO 19 · COMPARAR MODELOS CON VALIDACIÓN CRUZADA
#  Tema práctico: ¿QUÉ ALGORITMO ES MEJOR PARA MIS DATOS?
# ------------------------------------------------------------------------------
#  ¿QUÉ HACE?
#    Pone a COMPETIR 6 algoritmos con los mismos datos (la planta de los
#    ejemplos 08 a 12) y dice cuál gana.
#
#  ¿QUÉ ES LA VALIDACIÓN CRUZADA?
#    Si examinas al modelo UNA sola vez, la nota depende de la suerte
#    (de qué preguntas le tocaron en el examen). La validación cruzada:
#      1. Parte los datos en 5 trozos.
#      2. Entrena con 4 trozos y examina con el 5º.
#      3. Repite 5 veces, cambiando el trozo de examen.
#      4. Da la MEDIA de las 5 notas (y cuánto varían).
#
#        Vuelta 1: [EXAMEN][entrena][entrena][entrena][entrena]
#        Vuelta 2: [entrena][EXAMEN][entrena][entrena][entrena]
#        ...
#
#  ★ TRUCO: usamos PIPELINES para que los modelos que necesitan escalar
#    lo hagan automáticamente (y bien hecho, dentro de cada vuelta).
# ==============================================================================


# ==============================================================================
#  PASO 1 · IMPORTAR LIBRERÍAS
# ==============================================================================
import os                                          # para crear y abrir el .txt con la explicación del gráfico
import time                                        # para medir cuánto tarda cada modelo
import numpy as np                                 # cálculos con números
import matplotlib.pyplot as plt                    # gráficos
from sklearn.pipeline import make_pipeline         # unir escalado + modelo en un solo paso
from sklearn.preprocessing import StandardScaler   # escalador

# ★ ESPECÍFICO: la validación cruzada
from sklearn.model_selection import cross_val_score  # entrena y evalúa en varias vueltas

# Los competidores
from sklearn.linear_model import LogisticRegression  # regresión logística
from sklearn.neighbors import KNeighborsClassifier   # KNN
from sklearn.tree import DecisionTreeClassifier      # árbol de decisión
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier  # bosque y boosting
from sklearn.svm import SVC                          # SVM


# ==============================================================================
#  PASO 2 · CONSEGUIR LOS DATOS  (los de la planta, ejemplos 08 a 12)
# ==============================================================================
np.random.seed(42)                                 # semilla: siempre los mismos datos
humedad = np.random.uniform(0, 100, 400)           # humedad del suelo (%)
temperatura = np.random.uniform(10, 40, 400)       # temperatura (°C)
regar = (humedad < 15 + 60 * np.sin((temperatura - 10) / 30 * np.pi)).astype(int)  # regla oculta con frontera curva
errores = np.random.rand(400) < 0.03               # 3 % de ruido
regar[errores] = 1 - regar[errores]                # invertimos esos casos

X = np.column_stack([humedad, temperatura])        # tabla 400 x 2
y = regar                                          # respuestas (0/1)


# ==============================================================================
#  PASO 3 + 4 · PREPARAR LOS COMPETIDORES
#  ★ No separamos train/test a mano: la validación cruzada lo hace sola.
# ==============================================================================
competidores = {                                   # diccionario nombre -> modelo
    "Regresión logística": make_pipeline(StandardScaler(), LogisticRegression()),  # escalar + logística
    "KNN (K=15)":          make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=15)),  # escalar + KNN
    "Árbol de decisión":   DecisionTreeClassifier(max_depth=5, random_state=42),  # árbol (no necesita escalar)
    "Random Forest":       RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42),  # bosque
    "Gradient Boosting":   GradientBoostingClassifier(random_state=42),  # boosting
    "SVM (rbf)":           make_pipeline(StandardScaler(), SVC(kernel="rbf")),  # escalar + SVM
}                                                  # fin del diccionario


# ==============================================================================
#  PASO 5 + 7 · ENTRENAR Y EVALUAR CADA UNO 5 VECES
# ==============================================================================
resultados = {}                                    # nombre -> array con las 5 notas
print("Modelo                 Notas de las 5 vueltas          Media    Tiempo")  # cabecera
print("-" * 76)                                    # línea separadora
for nombre, modelo in competidores.items():        # recorremos cada competidor
    inicio = time.time()                           # hora de inicio (en segundos)
    notas = cross_val_score(modelo, X, y, cv=5, scoring="accuracy") * 100  # 5 vueltas; notas en %
    segundos = time.time() - inicio                # tiempo que ha tardado
    resultados[nombre] = notas                     # guardamos sus notas
    lista = " ".join(f"{n:4.0f}" for n in notas)   # las 5 notas como texto
    print(f"{nombre:22s} {lista}     {notas.mean():5.1f}% ±{notas.std():3.1f}  {segundos:5.2f}s")  # fila: notas, media ± desviación, tiempo


# ==============================================================================
#  PASO 6 · ¡Y EL GANADOR ES...!
# ==============================================================================
ganador = max(resultados, key=lambda n: resultados[n].mean())  # el nombre con la media más alta
print(f"\n🏆 Ganador: {ganador} con un {resultados[ganador].mean():.1f}% de media")  # anunciamos el ganador
print("\nOJO: con OTROS datos puede ganar OTRO. Por eso siempre hay que comparar.")  # advertencia
print("     El '±' indica cuánto varía la nota entre vueltas (pequeño = fiable).")    # aclaración


# ==============================================================================
#  PASO 8 · VISUALIZAR
# ==============================================================================
nombres = list(resultados)                         # lista de nombres de modelos
medias = [resultados[n].mean() for n in nombres]   # media de cada uno
desv = [resultados[n].std() for n in nombres]      # desviación (cuánto varía) de cada uno
colores = ["gold" if n == ganador else "steelblue" for n in nombres]  # el ganador en dorado

plt.figure(figsize=(11, 5))                        # ventana de 11 x 5
plt.barh(nombres, medias, xerr=desv, color=colores, capsize=5)  # barras horizontales con "bigotes" de error (xerr)
for i, m in enumerate(medias):                     # para cada barra...
    plt.text(m + 1.5, i, f"{m:.1f}%", va="center") # ...escribimos su nota a la derecha
plt.xlim(70, 102)                                  # el eje horizontal va de 70 a 102 para que se vean bien las diferencias
plt.title("Comparación de modelos (validación cruzada de 5 vueltas)")  # título
plt.xlabel("Acierto medio (%) · la rayita negra = cuánto varía")       # eje horizontal
plt.gca().invert_yaxis()                           # invierte el eje vertical para que el primer modelo salga arriba
plt.grid(alpha=0.3, axis="x")                      # cuadrícula vertical
plt.tight_layout()                                 # ajusta márgenes


# ==============================================================================
#  EXPLICACIÓN DEL GRÁFICO EN UN .TXT  (se crea y se abre al ejecutar)
# ==============================================================================
tabla = "".join(f"- {n:22s} {resultados[n].mean():5.1f} % ± {resultados[n].std():.1f}\n" for n in nombres)  # una línea por modelo
explicacion = f"""EXPLICACIÓN DEL GRÁFICO · 19 COMPARAR MODELOS CON VALIDACIÓN CRUZADA
===================================================================

¿QUÉ SE VE?
- Un gráfico de BARRAS HORIZONTALES. Cada barra es un algoritmo distinto, todos entrenados
  con los MISMOS datos (la planta de los ejemplos 08 a 12).
- Largo de la barra: el ACIERTO MEDIO (%) en las 5 vueltas de la validación cruzada.
  El número a la derecha de cada barra es ese acierto.
- RAYITA NEGRA en la punta de cada barra (bigote): cuánto VARÍA la nota entre las 5 vueltas
  (la desviación típica).
    Rayita corta = el modelo saca casi la misma nota siempre -> resultado FIABLE.
    Rayita larga = la nota depende mucho de qué datos le toquen -> menos fiable.
- La barra DORADA es el GANADOR (la media más alta). Las demás son azules.
- OJO: el eje horizontal empieza en 70 %, no en 0, para que se noten las diferencias.
  Diferencias de 1 o 2 puntos son pequeñas en realidad.

¿CÓMO SE INTERPRETA?
- La regresión logística suele quedar la última: solo sabe hacer fronteras rectas y la
  frontera real es curva.
- Los modelos que hacen curvas (KNN, SVM, bosques, boosting) quedan arriba y muy parejos.
- Si dos barras se solapan dentro de sus rayitas, en la práctica están EMPATADAS.

RESULTADOS DE ESTA EJECUCIÓN
{tabla}- Ganador: {ganador}
"""                                                # texto con la explicación
ruta_txt = os.path.splitext(os.path.abspath(__file__))[0] + "_explicacion.txt"  # misma carpeta y nombre que este .py + _explicacion.txt
with open(ruta_txt, "w", encoding="utf-8") as archivo:  # crea el .txt
    archivo.write(explicacion)                     # escribe la explicación
print(f"\nExplicación del gráfico guardada en: {ruta_txt}")  # avisamos de dónde está
os.startfile(ruta_txt)                             # abre el .txt en el Bloc de notas (Windows)

plt.show()                                         # muestra el gráfico
