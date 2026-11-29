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
import numpy as np
import matplotlib.pyplot as plt


# ==============================================================================
#  PASO 2 · CONSEGUIR LOS DATOS
#  Precio real ≈ 2.000 € por metro + 30.000 € fijos + algo de ruido
# ==============================================================================
np.random.seed(42)
metros = np.random.uniform(40, 200, 100)
precio = 2000 * metros + 30000 + np.random.normal(0, 20000, 100)


# ==============================================================================
#  PASO 3 · PREPARAR: ESCALAR                ★ MUY IMPORTANTE AQUÍ
#  Con números enormes (precios de 300.000) los pasos se vuelven locos.
#  Los pasamos a una escala pequeña (media 0, desviación 1) y al final deshacemos.
# ==============================================================================
x = (metros - metros.mean()) / metros.std()
y = (precio - precio.mean()) / precio.std()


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
historial_error = []
historial_rectas = []
n = len(x)

for epoca in range(epocas):
    prediccion = w * x + b                     # 1) predecir
    error = prediccion - y                     # 2) ¿cuánto me equivoco?
    mse = np.mean(error ** 2)                  #    error cuadrático medio
    grad_w = (2 / n) * np.sum(error * x)       # 3) gradiente: hacia dónde sube el error
    grad_b = (2 / n) * np.sum(error)
    w -= learning_rate * grad_w                # 4) paso HACIA ABAJO (por eso el "-")
    b -= learning_rate * grad_b
    historial_error.append(mse)
    if epoca in (0, 2, 5, 10, 30, epocas - 1):
        historial_rectas.append((epoca, w, b))
    if epoca % 20 == 0 or epoca == epocas - 1:
        print(f"Época {epoca:3d}  ->  error (MSE) = {mse:.4f}   w = {w:.3f}   b = {b:.3f}")


# ==============================================================================
#  PASO 6 · PREDECIR (deshaciendo la escala para hablar en euros)
# ==============================================================================
def predecir_euros(m2):
    x_esc = (m2 - metros.mean()) / metros.std()
    return (w * x_esc + b) * precio.std() + precio.mean()

pendiente_euros = w * precio.std() / metros.std()
corte_euros = predecir_euros(0)
print(f"\nLa recta aprendida es: precio ≈ {pendiente_euros:,.0f} × metros + {corte_euros:,.0f}")
print(f"Una casa de 100 m² costaría unos {predecir_euros(100):,.0f} €")


# ==============================================================================
#  PASO 7 · EVALUAR: COMPARAR CON SCIKIT-LEARN
#  sklearn usa una fórmula directa (mínimos cuadrados). Deberían salir casi iguales.
# ==============================================================================
from sklearn.linear_model import LinearRegression
sk = LinearRegression().fit(metros.reshape(-1, 1), precio)
print(f"scikit-learn dice:     precio ≈ {sk.coef_[0]:,.0f} × metros + {sk.intercept_:,.0f}")
print("¡Hemos llegado al mismo sitio bajando la montaña paso a paso!")

print("\nEfecto del learning_rate (error final tras 100 épocas):")
for lr in [0.001, 0.01, 0.1, 0.5, 1.1]:
    ww, bb = 0.0, 0.0
    for _ in range(100):
        e = ww * x + bb - y
        ww -= lr * (2 / n) * np.sum(e * x)
        bb -= lr * (2 / n) * np.sum(e)
    final = np.mean((ww * x + bb - y) ** 2)
    estado = "se ha ido al infinito" if not np.isfinite(final) or final > 10 else ""
    print(f"   learning_rate = {lr:<6} ->  error {final:10.4f}  {estado}")


# ==============================================================================
#  PASO 8 · VISUALIZAR
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

ax1.scatter(x, y, s=15, alpha=0.6, label="casas")
xs = np.linspace(x.min(), x.max(), 10)
for epoca, ww, bb in historial_rectas:
    ax1.plot(xs, ww * xs + bb, label=f"época {epoca}")
ax1.set_title("La recta se va colocando poco a poco")
ax1.set_xlabel("metros (escalados)")
ax1.set_ylabel("precio (escalado)")
ax1.legend()

ax2.plot(historial_error)
ax2.set_title("El error baja en cada época (curva de pérdida)")
ax2.set_xlabel("época")
ax2.set_ylabel("error (MSE)")

plt.tight_layout()
plt.show()
