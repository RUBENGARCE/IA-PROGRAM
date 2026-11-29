# ==============================================================================
#  EJEMPLO 24 · DESCENSO DE GRADIENTE (¿CÓMO APRENDE UN MODELO POR DENTRO?)
#  Familia: FUNDAMENTOS (lo que hay debajo de fit())
# ------------------------------------------------------------------------------
#  ¿QUÉ HACE?
#    Entrena una regresión lineal SIN scikit-learn, solo con numpy, para ver
#    qué pasa de verdad cuando escribimos modelo.fit(X, y).
#    Ejemplo: precio de una casa según sus metros (como el ejemplo 01).
#
#  ¿CÓMO APRENDE?
#    1. Empieza con una recta cualquiera (pendiente = 0, corte = 0).
#    2. Mide cuánto se equivoca  -> el ERROR (función de pérdida, MSE).
#    3. Calcula hacia dónde baja el error  -> el GRADIENTE.
#    4. Da un pasito en esa dirección       -> learning_rate.
#    5. Repite muchas veces (épocas).
#
#  IDEA PARA TONTITOS:
#    Estás en una montaña con niebla y quieres bajar al valle.
#    No ves nada, pero notas con los pies hacia dónde baja el suelo.
#    Das un paso hacia abajo... y otro... y otro... hasta llegar al fondo.
#    El fondo del valle = el error más pequeño = la mejor recta.
#
#  ★ LO ESPECIAL:
#    - learning_rate (tamaño del paso): pequeño = lento, grande = se pasa de largo.
#    - ¡Así entrenan TODAS las redes neuronales (ejemplos 07 y 25)!
# ==============================================================================


# ==============================================================================
#  PASO 1 · IMPORTAR LIBRERÍAS (solo numpy y matplotlib: nada de sklearn)
# ==============================================================================
import os                                      # para crear y abrir el .txt con la explicación del gráfico
import numpy as np                             # cálculos con números
import matplotlib.pyplot as plt                # gráficos


# ==============================================================================
#  PASO 2 · CONSEGUIR LOS DATOS
#  Precio real ≈ 2.000 € por metro + 30.000 € fijos + algo de ruido
# ==============================================================================
np.random.seed(42)                             # semilla: siempre los mismos datos
metros = np.random.uniform(40, 200, 100)       # 100 casas de 40 a 200 m²
precio = 2000 * metros + 30000 + np.random.normal(0, 20000, 100)  # regla oculta + ruido de ±20.000 €


# ==============================================================================
#  PASO 3 · PREPARAR: ESCALAR                ★ MUY IMPORTANTE AQUÍ
#  Con números enormes (precios de 300.000) los pasos se vuelven locos.
#  Los pasamos a una escala pequeña (media 0, desviación 1) y al final deshacemos.
# ==============================================================================
x = (metros - metros.mean()) / metros.std()    # restamos la media y dividimos entre la desviación (escalado manual)
y = (precio - precio.mean()) / precio.std()    # lo mismo con el precio


# ==============================================================================
#  PASO 4 · CREAR EL "MODELO": UNA RECTA  y = w·x + b
# ==============================================================================
w = 0.0          # pendiente (empieza sin saber nada)
b = 0.0          # corte con el eje
learning_rate = 0.05   # ★ tamaño del paso. Prueba 0.001, 0.05, 0.5 y 1.1
epocas = 100           # ★ cuántas vueltas


# ==============================================================================
#  PASO 5 · ENTRENAR: EL BUCLE DEL DESCENSO DE GRADIENTE
# ==============================================================================
historial_error = []                           # error en cada época (para la curva)
historial_rectas = []                          # algunas rectas intermedias (para dibujarlas)
n = len(x)                                     # número de casas

for epoca in range(epocas):                    # repetimos 100 veces
    prediccion = w * x + b                     # 1) predecir
    error = prediccion - y                     # 2) ¿cuánto me equivoco?
    mse = np.mean(error ** 2)                  #    error cuadrático medio
    grad_w = (2 / n) * np.sum(error * x)       # 3) gradiente: hacia dónde sube el error
    grad_b = (2 / n) * np.sum(error)           #    lo mismo para el corte b
    w -= learning_rate * grad_w                # 4) paso HACIA ABAJO (por eso el "-")
    b -= learning_rate * grad_b                #    lo mismo para b
    historial_error.append(mse)                # guardamos el error de esta época
    if epoca in (0, 2, 5, 10, 30, epocas - 1): # en algunas épocas concretas...
        historial_rectas.append((epoca, w, b)) # ...guardamos la recta para dibujarla
    if epoca % 20 == 0 or epoca == epocas - 1: # cada 20 épocas (y en la última)...
        print(f"Época {epoca:3d}  ->  error (MSE) = {mse:.4f}   w = {w:.3f}   b = {b:.3f}")  # ...mostramos cómo va


# ==============================================================================
#  PASO 6 · PREDECIR (deshaciendo la escala para hablar en euros)
# ==============================================================================
def predecir_euros(m2):                        # predice el precio en euros para unos metros dados
    x_esc = (m2 - metros.mean()) / metros.std()  # escalamos los metros igual que antes
    return (w * x_esc + b) * precio.std() + precio.mean()  # aplicamos la recta y deshacemos la escala del precio

pendiente_euros = w * precio.std() / metros.std()  # pendiente traducida a € por m²
corte_euros = predecir_euros(0)                # precio para 0 m² = corte en euros
print(f"\nLa recta aprendida es: precio ≈ {pendiente_euros:,.0f} × metros + {corte_euros:,.0f}")  # fórmula en euros
print(f"Una casa de 100 m² costaría unos {predecir_euros(100):,.0f} €")  # ejemplo


# ==============================================================================
#  PASO 7 · EVALUAR: COMPARAR CON SCIKIT-LEARN
#  sklearn usa una fórmula directa (mínimos cuadrados). Deberían salir casi iguales.
# ==============================================================================
from sklearn.linear_model import LinearRegression  # importamos aquí solo para comparar
sk = LinearRegression().fit(metros.reshape(-1, 1), precio)  # regresión lineal de scikit-learn
print(f"scikit-learn dice:     precio ≈ {sk.coef_[0]:,.0f} × metros + {sk.intercept_:,.0f}")  # su fórmula
print("¡Hemos llegado al mismo sitio bajando la montaña paso a paso!")  # conclusión

print("\nEfecto del learning_rate (error final tras 100 épocas):")  # título
for lr in [0.001, 0.01, 0.1, 0.5, 1.1]:        # probamos varios tamaños de paso
    ww, bb = 0.0, 0.0                          # empezamos de cero cada vez
    for _ in range(100):                       # 100 épocas ("_" = no nos importa el número)
        e = ww * x + bb - y                    # error
        ww -= lr * (2 / n) * np.sum(e * x)     # paso para w
        bb -= lr * (2 / n) * np.sum(e)         # paso para b
    final = np.mean((ww * x + bb - y) ** 2)    # error final
    estado = "se ha ido al infinito" if not np.isfinite(final) or final > 10 else ""  # avisamos si "explota"
    print(f"   learning_rate = {lr:<6} ->  error {final:10.4f}  {estado}")  # resultado


# ==============================================================================
#  PASO 8 · VISUALIZAR
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))  # dos gráficos lado a lado

ax1.scatter(x, y, s=15, alpha=0.6, label="casas")  # las casas (escaladas)
xs = np.linspace(x.min(), x.max(), 10)         # 10 valores de x para dibujar rectas
for epoca, ww, bb in historial_rectas:         # para cada recta guardada...
    ax1.plot(xs, ww * xs + bb, label=f"época {epoca}")  # ...la dibujamos con su época en la leyenda
ax1.set_title("La recta se va colocando poco a poco")  # título
ax1.set_xlabel("metros (escalados)")           # eje horizontal
ax1.set_ylabel("precio (escalado)")            # eje vertical
ax1.legend()                                   # leyenda

ax2.plot(historial_error)                      # curva del error época a época
ax2.set_title("El error baja en cada época (curva de pérdida)")  # título
ax2.set_xlabel("época")                        # eje horizontal
ax2.set_ylabel("error (MSE)")                  # eje vertical

plt.tight_layout()                             # ajusta márgenes


# ==============================================================================
#  EXPLICACIÓN DEL GRÁFICO EN UN .TXT  (se crea y se abre al ejecutar)
# ==============================================================================
explicacion = f"""EXPLICACIÓN DEL GRÁFICO · 24 DESCENSO DE GRADIENTE
=================================================

La ventana tiene DOS gráficos.

GRÁFICO IZQUIERDO: LA RECTA SE VA COLOCANDO
- Eje horizontal: los metros de cada casa, ESCALADOS (0 = la media; 1 = una desviación
  por encima). Por eso salen números pequeños y negativos en vez de m².
- Eje vertical: el precio, también escalado.
- PUNTOS: las 100 casas.
- LÍNEAS de colores: la recta del modelo en distintos momentos del entrenamiento
  (época 0, 2, 5, 10, 30 y la última). La leyenda dice qué color es cada época.
- En la época 0 la recta está casi plana (empieza sin saber nada). En cada época gira un
  poco hacia la nube de puntos, hasta que en las últimas ya pasa por el centro.

GRÁFICO DERECHO: CURVA DE PÉRDIDA
- Eje horizontal: la época (cada vuelta del bucle de entrenamiento).
- Eje vertical: el error (MSE) en esa época.
- El error baja MUY rápido al principio (los primeros pasos corrigen mucho) y luego se
  aplana: ha llegado al "fondo del valle" y ya casi no puede mejorar.
- Si el learning_rate fuera demasiado grande (por ejemplo 1.1) esta curva SUBIRÍA en vez
  de bajar: el modelo daría pasos tan largos que se pasaría de largo cada vez.

RESULTADOS DE ESTA EJECUCIÓN
- Nuestro descenso de gradiente: precio ≈ {pendiente_euros:,.0f} × metros + {corte_euros:,.0f}
- scikit-learn:                  precio ≈ {sk.coef_[0]:,.0f} × metros + {sk.intercept_:,.0f}
- Error final (MSE escalado): {historial_error[-1]:.4f}
"""                                            # texto con la explicación
ruta_txt = os.path.splitext(os.path.abspath(__file__))[0] + "_explicacion.txt"  # misma carpeta y nombre que este .py + _explicacion.txt
with open(ruta_txt, "w", encoding="utf-8") as archivo:  # crea el .txt
    archivo.write(explicacion)                 # escribe la explicación
print(f"\nExplicación del gráfico guardada en: {ruta_txt}")  # avisamos de dónde está
os.startfile(ruta_txt)                         # abre el .txt en el Bloc de notas (Windows)

plt.show()                                     # muestra el gráfico
