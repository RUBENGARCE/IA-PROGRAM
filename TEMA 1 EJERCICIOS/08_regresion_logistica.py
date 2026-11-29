# ==============================================================================
#  EJEMPLO 8 · REGRESIÓN LOGÍSTICA
#  Familia: APRENDIZAJE SUPERVISADO -> CLASIFICACIÓN
# ------------------------------------------------------------------------------
#  ¿QUÉ HACE?
#    Responde SÍ o NO dando también una PROBABILIDAD.
#    Aquí: ¿HAY QUE REGAR LA PLANTA?  según la HUMEDAD del suelo y la TEMPERATURA.
#
#  ¿CÓMO APRENDE?
#    Es la recta del ejemplo 1, pero "doblada" en forma de S (curva sigmoide)
#    para que el resultado siempre quede entre 0 y 1:
#        0.0 = seguro que NO      0.5 = ni idea      1.0 = seguro que SÍ
#
#  ★ LOS EJEMPLOS 08, 09, 10, 11 y 12 USAN LOS MISMOS DATOS.
#    Así puedes comparar qué tal lo hace cada algoritmo. Solo cambia el PASO 4.
# ==============================================================================


# ==============================================================================
#  PASO 1 · IMPORTAR LIBRERÍAS
# ==============================================================================
import os                                         # para crear y abrir el .txt con la explicación del gráfico
import numpy as np                                # cálculos con números
import matplotlib.pyplot as plt                   # gráficos
from sklearn.model_selection import train_test_split  # separar entrenamiento y prueba
from sklearn.metrics import accuracy_score, confusion_matrix  # % de aciertos y tabla de errores
from sklearn.preprocessing import StandardScaler  # escalador

# ★ ESPECÍFICO DE ESTE MODELO
from sklearn.linear_model import LogisticRegression  # la regresión logística


# ==============================================================================
#  PASO 2 · CONSEGUIR LOS DATOS  (los mismos en los ejemplos 08 a 12)
#  400 mediciones de un sensor en una maceta.
#  Regla oculta (el modelo NO la conoce):
#    - Con frío la planta bebe poco: solo se riega si la tierra está muy seca.
#    - Con temperatura templada bebe más: se riega antes.
#    - Con calor extremo (>35°) se evita regar: el agua se evapora y es
#      mejor esperar a la noche.
#  Por eso la frontera entre REGAR y NO REGAR es CURVA (como una montaña).
# ==============================================================================
np.random.seed(42)                                # semilla: siempre los mismos datos
humedad = np.random.uniform(0, 100, 400)          # humedad del suelo en % (400 valores al azar)
temperatura = np.random.uniform(10, 40, 400)      # temperatura en °C (400 valores al azar)

regar = (humedad < 15 + 60 * np.sin((temperatura - 10) / 30 * np.pi)).astype(int)   # frontera curva: se riega si la humedad está por debajo de una "montaña" (seno) que depende de la temperatura
errores = np.random.rand(400) < 0.03                            # 3% de "ruido"
regar[errores] = 1 - regar[errores]               # invertimos la respuesta en esos casos

X = np.column_stack([humedad, temperatura])       # tabla de 400 filas x 2 columnas
y = regar                                         # 0 = no regar, 1 = regar
clases = ["NO REGAR", "REGAR"]                    # nombre de cada clase
print(f"{len(X)} mediciones. Hay que regar en {y.sum()} de ellas.")  # y.sum() cuenta los 1


# ==============================================================================
#  PASO 3 · SEPARAR Y ESCALAR
# ==============================================================================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)  # 75 % entrenamiento, 25 % prueba
escalador = StandardScaler()                      # creamos el escalador
X_train = escalador.fit_transform(X_train)        # aprende la escala con entrenamiento y la aplica
X_test = escalador.transform(X_test)              # aplica la misma escala a prueba


# ==============================================================================
#  PASO 4 · CREAR EL MODELO               ★ ESPECÍFICO DE ESTE MODELO
#  C = cuánto se fía de los datos. C pequeño = más prudente, C grande = más atrevido.
# ==============================================================================
modelo = LogisticRegression(C=1.0)                # regresión logística con C normal


# ==============================================================================
#  PASO 5 · ENTRENAR
# ==============================================================================
modelo.fit(X_train, y_train)                      # aprende la frontera (una recta)


# ==============================================================================
#  PASO 6 · PREDECIR                      ★ predict_proba = la probabilidad
# ==============================================================================
predicciones = modelo.predict(X_test)             # 0/1 para cada dato de prueba

print("\nCasos nuevos:")                          # título
for caso in [[15, 35], [80, 15], [45, 30]]:       # tres plantas nuevas: [humedad, temperatura]
    caso_escalado = escalador.transform([caso])   # hay que escalarlas igual que los datos de entrenamiento
    prob = modelo.predict_proba(caso_escalado)[0, 1]  # [0, 1] = fila 0, columna 1 (probabilidad de REGAR)
    decision = clases[modelo.predict(caso_escalado)[0]]  # decisión final en texto
    print(f"   Humedad {caso[0]:3d}%, {caso[1]}°  ->  {decision:9s} (probabilidad de regar: {prob * 100:.0f}%)")  # resultado


# ==============================================================================
#  PASO 7 · EVALUAR
# ==============================================================================
acierto = accuracy_score(y_test, predicciones)    # proporción de aciertos
print(f"\nAcierta el {acierto * 100:.1f}%")      # en %
print("Matriz de confusión:\n", confusion_matrix(y_test, predicciones))  # tabla de aciertos/fallos
print("\nOJO: la frontera real es CURVA y la logística solo sabe hacer RECTAS.")  # limitación del modelo
print("     Compara con los ejemplos 09 a 12, que sí saben hacer curvas.")      # sugerencia


# ==============================================================================
#  PASO 8 · VISUALIZAR LA FRONTERA DE DECISIÓN
#  Pintamos de color cada zona según lo que respondería el modelo.
# ==============================================================================
xx, yy = np.meshgrid(np.linspace(0, 100, 200), np.linspace(10, 40, 200))  # rejilla de 200x200 puntos que cubre todo el gráfico
rejilla = escalador.transform(np.column_stack([xx.ravel(), yy.ravel()]))  # ravel aplana la rejilla en una lista; la escalamos
zz = modelo.predict_proba(rejilla)[:, 1].reshape(xx.shape)  # probabilidad de regar en cada punto, recolocada en forma de rejilla

plt.figure(figsize=(9, 6))                        # ventana de 9 x 6
plt.contourf(xx, yy, zz, levels=20, cmap="RdYlBu_r", alpha=0.6)  # colorea el fondo según la probabilidad (20 tonos)
plt.colorbar(label="Probabilidad de REGAR")       # barra de colores a la derecha
plt.contour(xx, yy, zz, levels=[0.5], colors="black", linewidths=2)  # línea negra donde la probabilidad es 50 % (la frontera)
plt.scatter(humedad, temperatura, c=y, cmap="RdYlBu_r", edgecolors="k", s=25)  # los datos reales, coloreados por su clase
plt.title(f"Regresión logística (acierto {acierto * 100:.0f}%) · línea negra = frontera")  # título
plt.xlabel("Humedad del suelo (%)")               # eje horizontal
plt.ylabel("Temperatura (°C)")                    # eje vertical
plt.tight_layout()                                # ajusta márgenes


# ==============================================================================
#  EXPLICACIÓN DEL GRÁFICO EN UN .TXT  (se crea y se abre al ejecutar)
# ==============================================================================
explicacion = f"""EXPLICACIÓN DEL GRÁFICO · 08 REGRESIÓN LOGÍSTICA
================================================

¿QUÉ SE VE?
- Eje horizontal: la humedad del suelo (%).
- Eje vertical: la temperatura (°C).
- PUNTOS: las 400 mediciones reales.
    ROJO = había que REGAR.   AZUL = NO había que regar.
- FONDO de colores: lo que el modelo piensa en cada zona del gráfico.
    Rojo intenso = está muy seguro de que hay que REGAR.
    Azul intenso = está muy seguro de que NO hay que regar.
    Amarillo = duda (probabilidad cerca del 50 %).
  La barra de la derecha traduce cada color a una probabilidad.
- LÍNEA NEGRA: la FRONTERA de decisión (probabilidad = 50 %). A un lado decide REGAR
  y al otro NO REGAR.

¿CÓMO SE INTERPRETA?
- Los puntos rojos forman una "montaña" a la izquierda (tierra seca), más alta con
  temperaturas medias: esa es la frontera REAL, que es CURVA.
- La regresión logística solo sabe trazar una línea RECTA, así que no puede seguir la
  forma de montaña. Por eso hay puntos rojos en zona azul y al revés: son sus errores.
- Compáralo con los ejemplos 09 a 12, que usan los mismos datos y sí dibujan curvas.

RESULTADOS DE ESTA EJECUCIÓN
- Acierto con datos de prueba: {acierto * 100:.1f} %
"""                                               # texto con la explicación
ruta_txt = os.path.splitext(os.path.abspath(__file__))[0] + "_explicacion.txt"  # misma carpeta y nombre que este .py + _explicacion.txt
with open(ruta_txt, "w", encoding="utf-8") as archivo:  # crea el .txt
    archivo.write(explicacion)                    # escribe la explicación
print(f"\nExplicación del gráfico guardada en: {ruta_txt}")  # avisamos de dónde está
os.startfile(ruta_txt)                            # abre el .txt en el Bloc de notas (Windows)

plt.show()                                        # muestra el gráfico
