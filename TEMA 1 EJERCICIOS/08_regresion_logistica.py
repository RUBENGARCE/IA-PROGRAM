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
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler

# ★ ESPECÍFICO DE ESTE MODELO
from sklearn.linear_model import LogisticRegression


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
np.random.seed(42)
humedad = np.random.uniform(0, 100, 400)          # humedad del suelo en %
temperatura = np.random.uniform(10, 40, 400)      # temperatura en °C

regar = (humedad < 15 + 60 * np.sin((temperatura - 10) / 30 * np.pi)).astype(int)   # frontera curva
errores = np.random.rand(400) < 0.03                            # 3% de "ruido"
regar[errores] = 1 - regar[errores]

X = np.column_stack([humedad, temperatura])
y = regar
clases = ["NO REGAR", "REGAR"]
print(f"{len(X)} mediciones. Hay que regar en {y.sum()} de ellas.")


# ==============================================================================
#  PASO 3 · SEPARAR Y ESCALAR
# ==============================================================================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
escalador = StandardScaler()
X_train = escalador.fit_transform(X_train)
X_test = escalador.transform(X_test)


# ==============================================================================
#  PASO 4 · CREAR EL MODELO               ★ ESPECÍFICO DE ESTE MODELO
#  C = cuánto se fía de los datos. C pequeño = más prudente, C grande = más atrevido.
# ==============================================================================
modelo = LogisticRegression(C=1.0)


# ==============================================================================
#  PASO 5 · ENTRENAR
# ==============================================================================
modelo.fit(X_train, y_train)


# ==============================================================================
#  PASO 6 · PREDECIR                      ★ predict_proba = la probabilidad
# ==============================================================================
predicciones = modelo.predict(X_test)

print("\nCasos nuevos:")
for caso in [[15, 35], [80, 15], [45, 30]]:
    caso_escalado = escalador.transform([caso])
    prob = modelo.predict_proba(caso_escalado)[0, 1]
    decision = clases[modelo.predict(caso_escalado)[0]]
    print(f"   Humedad {caso[0]:3d}%, {caso[1]}°  ->  {decision:9s} (probabilidad de regar: {prob * 100:.0f}%)")


# ==============================================================================
#  PASO 7 · EVALUAR
# ==============================================================================
acierto = accuracy_score(y_test, predicciones)
print(f"\nAcierta el {acierto * 100:.1f}%")
print("Matriz de confusión:\n", confusion_matrix(y_test, predicciones))
print("\nOJO: la frontera real es CURVA y la logística solo sabe hacer RECTAS.")
print("     Compara con los ejemplos 09 a 12, que sí saben hacer curvas.")


# ==============================================================================
#  PASO 8 · VISUALIZAR LA FRONTERA DE DECISIÓN
#  Pintamos de color cada zona según lo que respondería el modelo.
# ==============================================================================
xx, yy = np.meshgrid(np.linspace(0, 100, 200), np.linspace(10, 40, 200))
rejilla = escalador.transform(np.column_stack([xx.ravel(), yy.ravel()]))
zz = modelo.predict_proba(rejilla)[:, 1].reshape(xx.shape)

plt.figure(figsize=(9, 6))
plt.contourf(xx, yy, zz, levels=20, cmap="RdYlBu_r", alpha=0.6)
plt.colorbar(label="Probabilidad de REGAR")
plt.contour(xx, yy, zz, levels=[0.5], colors="black", linewidths=2)
plt.scatter(humedad, temperatura, c=y, cmap="RdYlBu_r", edgecolors="k", s=25)
plt.title(f"Regresión logística (acierto {acierto * 100:.0f}%) · línea negra = frontera")
plt.xlabel("Humedad del suelo (%)")
plt.ylabel("Temperatura (°C)")
plt.tight_layout()
plt.show()
