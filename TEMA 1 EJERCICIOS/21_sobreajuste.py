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
import os                                         # para crear y abrir el .txt con la explicación del gráfico
import numpy as np                                # cálculos con números
import matplotlib.pyplot as plt                   # gráficos
from sklearn.model_selection import train_test_split  # separar entrenamiento y prueba
from sklearn.metrics import accuracy_score        # % de aciertos
from sklearn.tree import DecisionTreeClassifier   # árbol de decisión


# ==============================================================================
#  PASO 2 · CONSEGUIR LOS DATOS (la planta, con MÁS ruido: 12%)
#  Más ruido = más "errores" que un modelo memorión intentará aprenderse.
# ==============================================================================
np.random.seed(42)                                # semilla: siempre los mismos datos
humedad = np.random.uniform(0, 100, 400)          # humedad del suelo (%)
temperatura = np.random.uniform(10, 40, 400)      # temperatura (°C)
regar = (humedad < 15 + 60 * np.sin((temperatura - 10) / 30 * np.pi)).astype(int)  # regla oculta con frontera curva
errores = np.random.rand(400) < 0.12              # 12 % de ruido (más que en los otros ejemplos)
regar[errores] = 1 - regar[errores]               # invertimos esos casos

X = np.column_stack([humedad, temperatura])       # tabla 400 x 2
y = regar                                         # respuestas (0/1)


# ==============================================================================
#  PASO 3 · SEPARAR
# ==============================================================================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)  # 70 % / 30 %


# ==============================================================================
#  PASO 4 + 5 + 7 · PROBAR ÁRBOLES CADA VEZ MÁS PROFUNDOS
# ==============================================================================
profundidades = range(1, 21)                      # profundidades de 1 a 20
notas_train, notas_test = [], []                  # dos listas vacías para guardar las notas

print("Profundidad | Entrenamiento | Prueba  | Diagnóstico")  # cabecera
print("-" * 62)                                   # línea separadora
for p in profundidades:                           # para cada profundidad...
    arbol = DecisionTreeClassifier(max_depth=p, random_state=42)  # árbol con esa profundidad
    arbol.fit(X_train, y_train)                   # lo entrenamos
    tr = accuracy_score(y_train, arbol.predict(X_train)) * 100  # nota en entrenamiento ("los apuntes")
    te = accuracy_score(y_test, arbol.predict(X_test)) * 100    # nota en prueba ("el examen")
    notas_train.append(tr)                        # guardamos la nota de entrenamiento
    notas_test.append(te)                         # guardamos la nota de prueba

    if tr - te > 10:                       # mucha diferencia entre apuntes y examen
        diagnostico = "⚠️ SOBREAJUSTE (memoriza)"
    elif tr < 80:                          # ni siquiera aprende bien los apuntes
        diagnostico = "😴 Infraajuste (muy simple)"
    else:                                  # ni una cosa ni otra
        diagnostico = "✅ Equilibrado"
    if p in (1, 2, 3, 4, 5, 6, 8, 10, 15, 20):    # solo mostramos algunas profundidades para no llenar la pantalla
        print(f"     {p:2d}     |    {tr:5.1f}%     | {te:5.1f}%  | {diagnostico}")  # fila de la tabla


# ==============================================================================
#  PASO 6 · ¿CUÁL ES LA MEJOR PROFUNDIDAD?
# ==============================================================================
mejor = profundidades[int(np.argmax(notas_test))] # la profundidad con mejor nota en prueba
print(f"\n✅ La mejor profundidad es {mejor}: nota en prueba {max(notas_test):.1f}%")  # resultado
print(f"⚠️ Con profundidad 20 saca un {notas_train[-1]:.0f}% en entrenamiento "
      f"pero solo un {notas_test[-1]:.0f}% en prueba.")  # [-1] = último elemento (profundidad 20)
print("\nCÓMO EVITAR EL SOBREAJUSTE:")            # consejos
print("   - Limitar la complejidad (max_depth, grado del polinomio...)")  # consejo 1
print("   - Conseguir MÁS datos")                 # consejo 2
print("   - Usar validación cruzada (ejemplo 19) y GridSearch (ejemplo 20)")  # consejo 3
print("   - Usar bosques (Random Forest) en vez de un solo árbol")  # consejo 4


# ==============================================================================
#  PASO 8 · VISUALIZAR
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5), gridspec_kw={"width_ratios": [1.3, 1]})  # dos gráficos; el izquierdo un 30 % más ancho

ax1.plot(profundidades, notas_train, "o-", color="royalblue", label="Entrenamiento (los apuntes)")  # línea azul: nota de entrenamiento
ax1.plot(profundidades, notas_test, "o-", color="orangered", label="Prueba (el examen)")  # línea roja: nota de prueba
ax1.axvline(mejor, color="green", linestyle="--", label=f"Mejor profundidad = {mejor}")  # línea vertical verde en la mejor
ax1.axvspan(0.5, 2.5, color="gray", alpha=0.15)   # franja gris: zona de infraajuste
ax1.axvspan(mejor + 3, 20.5, color="red", alpha=0.08)  # franja roja: zona de sobreajuste
ax1.text(1.5, 72, "Infra-\najuste", ha="center", fontsize=9)  # texto en la zona gris
ax1.text(16, 72, "SOBREAJUSTE", ha="center", fontsize=11, color="darkred")  # texto en la zona roja
ax1.set_ylim(70, 101)                             # eje vertical de 70 a 101
ax1.set_xlabel("Profundidad del árbol (complejidad)")  # eje horizontal
ax1.set_ylabel("Acierto (%)")                     # eje vertical
ax1.set_title("Cuanto más complejo, más memoriza... pero no mejora en el examen")  # título
ax1.legend(loc="lower right")                     # leyenda abajo a la derecha
ax1.grid(alpha=0.3)                               # cuadrícula

# Frontera del árbol memorión (profundidad 20)
memorion = DecisionTreeClassifier(max_depth=20, random_state=42).fit(X_train, y_train)  # árbol muy profundo
xx, yy = np.meshgrid(np.linspace(0, 100, 300), np.linspace(10, 40, 300))  # rejilla de 300x300 puntos
zz = memorion.predict(np.column_stack([xx.ravel(), yy.ravel()])).reshape(xx.shape)  # decisión en cada punto
ax2.contourf(xx, yy, zz, cmap="RdYlBu_r", alpha=0.4)  # colorea las zonas
ax2.scatter(X_train[:, 0], X_train[:, 1], c=y_train, cmap="RdYlBu_r", edgecolors="k", s=15)  # datos de entrenamiento
ax2.set_title("Árbol de profundidad 20: islitas para cada error ✗")  # título
ax2.set_xlabel("Humedad (%)")                     # eje horizontal
ax2.set_ylabel("Temperatura (°C)")                # eje vertical

plt.tight_layout()                                # ajusta márgenes


# ==============================================================================
#  EXPLICACIÓN DEL GRÁFICO EN UN .TXT  (se crea y se abre al ejecutar)
# ==============================================================================
explicacion = f"""EXPLICACIÓN DEL GRÁFICO · 21 SOBREAJUSTE (OVERFITTING)
=====================================================

La ventana tiene DOS gráficos.

GRÁFICO IZQUIERDO: NOTA SEGÚN LA COMPLEJIDAD
- Eje horizontal: la profundidad del árbol (de 1 a 20) = lo complejo que es el modelo.
- Eje vertical: el % de aciertos.
- Línea AZUL: la nota con los datos de ENTRENAMIENTO ("los apuntes" que ya ha visto).
- Línea ROJA: la nota con los datos de PRUEBA ("el examen" con preguntas nuevas).
- Línea VERDE discontinua: la mejor profundidad (la que saca más nota en el examen).
- Franja GRIS a la izquierda: zona de INFRAAJUSTE. El árbol es tan simple que saca poca
  nota en las dos cosas.
- Franja ROJA a la derecha: zona de SOBREAJUSTE. La línea azul sigue subiendo hasta casi
  el 100 % (se aprende los apuntes de memoria, incluidos los errores), pero la roja se
  estanca o BAJA. La distancia entre las dos líneas es el sobreajuste.

GRÁFICO DERECHO: LA FRONTERA DE UN ÁRBOL "MEMORIÓN" (profundidad 20)
- Eje horizontal: humedad (%).   Eje vertical: temperatura (°C).
- Puntos: datos de entrenamiento (rojo = regar, azul = no regar).
- Fondo: la decisión del árbol.
- Se ven muchas "ISLITAS" pequeñas: el árbol ha hecho una zona especial para cada punto de
  ruido. Así acierta todos los apuntes, pero con datos nuevos esas islitas son errores.

RESULTADOS DE ESTA EJECUCIÓN
- Mejor profundidad: {mejor} (nota en prueba {max(notas_test):.1f} %)
- Profundidad 20: {notas_train[-1]:.0f} % en entrenamiento, pero solo {notas_test[-1]:.0f} % en prueba.
"""                                               # texto con la explicación
ruta_txt = os.path.splitext(os.path.abspath(__file__))[0] + "_explicacion.txt"  # misma carpeta y nombre que este .py + _explicacion.txt
with open(ruta_txt, "w", encoding="utf-8") as archivo:  # crea el .txt
    archivo.write(explicacion)                    # escribe la explicación
print(f"\nExplicación del gráfico guardada en: {ruta_txt}")  # avisamos de dónde está
os.startfile(ruta_txt)                            # abre el .txt en el Bloc de notas (Windows)

plt.show()                                        # muestra el gráfico
