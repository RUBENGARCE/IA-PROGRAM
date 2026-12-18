temperaturas = [18.5, 21.2, 19.8]

print("temperaturas")
print(temperaturas)

ciudad = "Huesca"          # primero se crea
print("ciudad")
print(ciudad)              # después se usa
print("Vivo en", ciudad)

temperaturas = [18.5, 21.2, 19.8, 23.1, 25.4, 300]
media = sum(temperaturas) / len(temperaturas)
print("Temperatura media:", media)

gastos = [12.5, 8.0, 20.0]
total = sum(gastos)
media = total / len(gastos)
print("Total:", total)
print("Media:", media)


temperaturas = [18.5, 21.2, 19.8, 23.1, 25.4]
print("Primera:", temperaturas[0])
print("Última:", temperaturas[-1])

temperaturas = [18.5, 21.2, 19.8, 23.1, 25.4]
media = sum(temperaturas) / len(temperaturas)
print("Temperatura media:", media)

# Nuevas preguntas
maxima = max(temperaturas)
minima = min(temperaturas)
print("Temperatura máxima:", maxima)
print("Temperatura mínima:", minima)

temperaturas = [18.5, 21.2, 19.8, 23.1, 25.4]
maxima = max(temperaturas)
umbral_calor = 25
if maxima > umbral_calor:
    print("¡Aviso! Se ha superado el umbral de calor:", umbral_calor)
else:
    print("Todo dentro de lo normal.")
    
    temperaturas = [18.5, 21.2, 19.8, 23.1, 25.4]
contador = 0
for t in temperaturas:
    if t > 20:
        contador = contador + 1
print("Días por encima de 20 grados:", contador)

temperaturas = [0, 21.2, 19.8, 23.1, 25.4,3000]
print("\n=== EVOLUCIÓN DÍA A DÍA ===")
for i in range(1, len(temperaturas)):
    diferencia = temperaturas[i] - temperaturas[i - 1]
    if diferencia > 0:
        tendencia = "🔺 sube"
    elif diferencia < 0:
        tendencia = "🔻 baja"
    else:
        tendencia = "➖ igual"
    print(f"Día {i} → Día {i+1}: {tendencia} ({round(diferencia, 2)} ºC)")
    
    
    temperaturas = [18.5, 21.2, 19.8, 23.1, 25.4]
resultado = []
for t in temperaturas:
    if t < 20:
        etiqueta = "frío"
    elif t <= 25:
        etiqueta = "templado"
    else:
        etiqueta = "calor"
    resultado.append((t, etiqueta))
print(resultado)

def saludar(nombre):
    return "Hola, " + nombre

mensaje = saludar("Ana")
print(mensaje)

with open("datos.csv", "r", encoding="utf-8") as f:
    lineas = f.readlines()

for linea in lineas:
    print(linea.strip())