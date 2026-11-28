# ==============================================================================
#  EJEMPLO 21 · SOBREAJUSTE (OVERFITTING)
#  Tema práctico: EL ERROR MÁS COMÚN AL EMPEZAR
# ------------------------------------------------------------------------------
#  ¿QUÉ ES?
#    Un modelo demasiado complejo se APRENDE DE MEMORIA los datos de
#    entrenamiento (incluidos los errores y el ruido) en vez de aprender
#    la regla general. Resultado:
#       - Nota en ENTRENAMIENTO: altísima (¡casi 100%!)
#       - Nota en PRUEBA (datos nuevos): mucho peor
#
#  IDEA PARA TONTITOS:
#    Un alumno que se aprende de memoria las respuestas de los exámenes del
#    año pasado. Si le ponen las mismas preguntas, saca un 10. Si le ponen
#    preguntas nuevas, suspende, porque nunca entendió nada.
#
#  LO CONTRARIO: INFRAAJUSTE (underfitting)
#    Un modelo demasiado simple que no aprende ni lo básico.
#    Nota baja en entrenamiento Y en prueba.
#
#  ¿QUÉ HACEMOS?
#    Un árbol de decisión con profundidad de 1 a 20 y miramos las dos notas.
# ==============================================================================


# ==============================================================================
#  PASO 1 · IMPORTAR LIBRERÍAS
# ==============================================================================
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier


# ==============================================================================
#  PASO 2 · CONSEGUIR LOS DATOS (la planta, con MÁS ruido: 12%)
#  Más ruido = más "errores" que un modelo memorión intentará aprenderse.
# ==============================================================================
np.random.seed(42)
humedad = np.random.uniform(0, 100, 400)
temperatura = np.random.uniform(10, 40, 400)
regar = (humedad < 15 + 60 * np.sin((temperatura - 10) / 30 * np.pi)).astype(int)
errores = np.random.rand(400) < 0.12
regar[errores] = 1 - regar[errores]

X = np.column_stack([humedad, temperatura])
y = regar


# ==============================================================================
#  PASO 3 · SEPARAR
# ==============================================================================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)


# ==============================================================================
#  PASO 4 + 5 + 7 · PROBAR ÁRBOLES CADA VEZ MÁS PROFUNDOS
# ==============================================================================
profundidades = range(1, 21)
notas_train, notas_test = [], []

print("Profundidad | Entrenamiento | Prueba  | Diagnóstico")
print("-" * 62)
for p in profundidades:
    arbol = DecisionTreeClassifier(max_depth=p, random_state=42)
    arbol.fit(X_train, y_train)
    tr = accuracy_score(y_train, arbol.predict(X_train)) * 100
    te = accuracy_score(y_test, arbol.predict(X_test)) * 100
    notas_train.append(tr)
    notas_test.append(te)

    if tr - te > 10:                       # mucha diferencia entre apuntes y examen
        diagnostico = "⚠️ SOBREAJUSTE (memoriza)"
    elif tr < 80:                          # ni siquiera aprende bien los apuntes
        diagnostico = "😴 Infraajuste (muy simple)"
    else:
        diagnostico = "✅ Equilibrado"
    if p in (1, 2, 3, 4, 5, 6, 8, 10, 15, 20):
        print(f"     {p:2d}     |    {tr:5.1f}%     | {te:5.1f}%  | {diagnostico}")


# ==============================================================================
#  PASO 6 · ¿CUÁL ES LA MEJOR PROFUNDIDAD?
# ==============================================================================
mejor = profundidades[int(np.argmax(notas_test))]
print(f"\n✅ La mejor profundidad es {mejor}: nota en prueba {max(notas_test):.1f}%")
print(f"⚠️ Con profundidad 20 saca un {notas_train[-1]:.0f}% en entrenamiento "
      f"pero solo un {notas_test[-1]:.0f}% en prueba.")
print("\nCÓMO EVITAR EL SOBREAJUSTE:")
print("   - Limitar la complejidad (max_depth, grado del polinomio...)")
print("   - Conseguir MÁS datos")
print("   - Usar validación cruzada (ejemplo 19) y GridSearch (ejemplo 20)")
print("   - Usar bosques (Random Forest) en vez de un solo árbol")


# ==============================================================================
#  PASO 8 · VISUALIZAR
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5), gridspec_kw={"width_ratios": [1.3, 1]})

ax1.plot(profundidades, notas_train, "o-", color="royalblue", label="Entrenamiento (los apuntes)")
ax1.plot(profundidades, notas_test, "o-", color="orangered", label="Prueba (el examen)")
ax1.axvline(mejor, color="green", linestyle="--", label=f"Mejor profundidad = {mejor}")
ax1.axvspan(0.5, 2.5, color="gray", alpha=0.15)
ax1.axvspan(mejor + 3, 20.5, color="red", alpha=0.08)
ax1.text(1.5, 72, "Infra-\najuste", ha="center", fontsize=9)
ax1.text(16, 72, "SOBREAJUSTE", ha="center", fontsize=11, color="darkred")
ax1.set_ylim(70, 101)
ax1.set_xlabel("Profundidad del árbol (complejidad)")
ax1.set_ylabel("Acierto (%)")
ax1.set_title("Cuanto más complejo, más memoriza... pero no mejora en el examen")
ax1.legend(loc="lower right")
ax1.grid(alpha=0.3)

# Frontera del árbol memorión (profundidad 20)
memorion = DecisionTreeClassifier(max_depth=20, random_state=42).fit(X_train, y_train)
xx, yy = np.meshgrid(np.linspace(0, 100, 300), np.linspace(10, 40, 300))
zz = memorion.predict(np.column_stack([xx.ravel(), yy.ravel()])).reshape(xx.shape)
ax2.contourf(xx, yy, zz, cmap="RdYlBu_r", alpha=0.4)
ax2.scatter(X_train[:, 0], X_train[:, 1], c=y_train, cmap="RdYlBu_r", edgecolors="k", s=15)
ax2.set_title("Árbol de profundidad 20: islitas para cada error ✗")
ax2.set_xlabel("Humedad (%)")
ax2.set_ylabel("Temperatura (°C)")

plt.tight_layout()
plt.show()
