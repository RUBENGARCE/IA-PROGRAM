# ==============================================================================
#  EJEMPLO 2 · CLASIFICACIÓN CON ÁRBOL DE DECISIÓN
#  Familia: APRENDIZAJE SUPERVISADO -> CLASIFICACIÓN
# ------------------------------------------------------------------------------
#  ¿QUÉ HACE?
#    Predice una CATEGORÍA (un SÍ o un NO, un tipo...).
#    Aquí: ¿ENCIENDO LA CALEFACCIÓN?  según la TEMPERATURA y la HORA.
#
#  ¿CÓMO APRENDE?
#    Se hace preguntas en forma de árbol:
#         ¿Temperatura < 18°?
#            ├── SÍ -> ¿Hora entre 7 y 23?  -> SÍ: ENCENDER / NO: APAGAR
#            └── NO -> APAGAR
#    El algoritmo descubre SOLO cuáles son las mejores preguntas.
#
#  DIFERENCIA CON EL EJEMPLO 1:
#    Regresión  -> responde un NÚMERO   (271.410 €)
#    Clasificación -> responde una CLASE (ENCENDER / APAGAR)
# ==============================================================================


# ==============================================================================
#  PASO 1 · IMPORTAR LIBRERÍAS
# ==============================================================================
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

# ★ ESPECÍFICO DE CLASIFICACIÓN: métricas para medir aciertos de categorías
from sklearn.metrics import accuracy_score, confusion_matrix

# ★ ESPECÍFICO DE ESTE MODELO
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree


# ==============================================================================
#  PASO 2 · CONSEGUIR LOS DATOS
#  Inventamos 300 momentos del día con su temperatura y si la calefacción
#  estaba encendida (1) o apagada (0).
# ==============================================================================
np.random.seed(42)

temperatura = np.random.uniform(5, 30, 300)          # de 5° a 30°
hora = np.random.randint(0, 24, 300)                 # de 0 a 23 h

# Regla "oculta" que el modelo debe descubrir:
#   se enciende si hace frío (< 18°) Y estamos despiertos (7h a 23h)
encendida = ((temperatura < 18) & (hora >= 7) & (hora < 23)).astype(int)

# Metemos un 5% de errores (a veces alguien la enciende "porque sí")
errores = np.random.rand(300) < 0.05
encendida[errores] = 1 - encendida[errores]

# ★ Ahora X tiene DOS columnas (dos datos de entrada)
X = np.column_stack([temperatura, hora])
y = encendida                                        # 0 = APAGAR, 1 = ENCENDER

nombres_entradas = ["temperatura", "hora"]
nombres_clases = ["APAGAR", "ENCENDER"]

print("Primeros 5 ejemplos:")
for t, h, e in zip(temperatura[:5], hora[:5], encendida[:5]):
    print(f"   {t:5.1f}°  a las {h:2d}h  ->  {nombres_clases[e]}")


# ==============================================================================
#  PASO 3 · SEPARAR EN ENTRENAMIENTO Y PRUEBA
# ==============================================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# ==============================================================================
#  PASO 4 · CREAR EL MODELO               ★ ESPECÍFICO DE ESTE MODELO
#  max_depth = cuántas preguntas seguidas puede hacer como máximo.
#    - Poco (1-2): demasiado simple, se equivoca mucho.
#    - Mucho (20): se aprende de memoria los datos (incluso los errores).
#    - 3 es un buen punto para este problema.
# ==============================================================================
modelo = DecisionTreeClassifier(max_depth=3, random_state=42)


# ==============================================================================
#  PASO 5 · ENTRENAR
# ==============================================================================
modelo.fit(X_train, y_train)

# ★ ESPECÍFICO: ¡el árbol se puede leer como un texto!
print("\nPreguntas que ha aprendido el árbol:")
print(export_text(modelo, feature_names=nombres_entradas))


# ==============================================================================
#  PASO 6 · PREDECIR
# ==============================================================================
predicciones = modelo.predict(X_test)

# Probar casos nuevos: [temperatura, hora]
casos = [[12, 9], [12, 3], [25, 15]]
for caso in casos:
    resultado = modelo.predict([caso])[0]
    print(f"Si hace {caso[0]}° a las {caso[1]}h  ->  {nombres_clases[resultado]}")


# ==============================================================================
#  PASO 7 · EVALUAR                        ★ ESPECÍFICO DE CLASIFICACIÓN
#  - Accuracy (exactitud): % de veces que acierta.
#  - Matriz de confusión: tabla que dice EN QUÉ se equivoca.
#                       predijo APAGAR   predijo ENCENDER
#     era APAGAR      [   aciertos          fallos       ]
#     era ENCENDER    [   fallos            aciertos     ]
# ==============================================================================
acierto = accuracy_score(y_test, predicciones)
print(f"\nAcierta el {acierto * 100:.0f}% de las veces")

print("\nMatriz de confusión:")
print(confusion_matrix(y_test, predicciones))


# ==============================================================================
#  PASO 8 · VISUALIZAR
#  Izquierda: los datos coloreados.  Derecha: el árbol dibujado.
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

colores = ["royalblue" if v == 0 else "orangered" for v in y]
ax1.scatter(temperatura, hora, c=colores, alpha=0.7)
ax1.set_title("Azul = APAGAR   |   Rojo = ENCENDER")
ax1.set_xlabel("Temperatura (°C)")
ax1.set_ylabel("Hora del día")
ax1.grid(alpha=0.3)

plot_tree(modelo, feature_names=nombres_entradas, class_names=nombres_clases,
          filled=True, rounded=True, ax=ax2, fontsize=9)
ax2.set_title("El árbol de decisiones aprendido")

plt.tight_layout()
plt.show()
