# ======================================================================
# RETOS/generador_csv_casas.py  ->  Generador de datos de viviendas (CSV)
# Hace 10 preguntas y genera datos aleatorios de casas y un resumen
# estadístico por ciudad y barrio en dos archivos .csv.
# ======================================================================

"""
Generador de datos estadísticos de casas y ciudades.

Hace 10 preguntas y, con las respuestas, genera datos aleatorios (pero
coherentes) de viviendas: metros cuadrados, habitaciones, baños, barrio,
precio previo, precio actual, etc.

Crea dos archivos .csv:
  - <nombre>.csv          -> una fila por casa
  - <nombre>_resumen.csv  -> estadísticas por ciudad y barrio

Solo usa la librería estándar de Python.
"""

import csv
import random
import statistics


# ---------------------------------------------------------------------------
# Funciones para preguntar con validación
# ---------------------------------------------------------------------------

def preguntar_texto(pregunta, por_defecto):
    respuesta = input(f"{pregunta} [{por_defecto}]: ").strip()
    return respuesta or por_defecto


def preguntar_entero(pregunta, por_defecto, minimo=None, maximo=None):
    while True:
        respuesta = input(f"{pregunta} [{por_defecto}]: ").strip()
        if not respuesta:
            return por_defecto
        try:
            valor = int(respuesta)
        except ValueError:
            print("  -> Escribe un número entero.")
            continue
        if minimo is not None and valor < minimo:
            print(f"  -> Debe ser como mínimo {minimo}.")
            continue
        if maximo is not None and valor > maximo:
            print(f"  -> Debe ser como máximo {maximo}.")
            continue
        return valor


def preguntar_rango(pregunta, por_defecto):
    """Pide un rango tipo '50-200' y devuelve (min, max)."""
    texto_defecto = f"{por_defecto[0]}-{por_defecto[1]}"
    while True:
        respuesta = input(f"{pregunta} [{texto_defecto}]: ").strip()
        if not respuesta:
            return por_defecto
        try:
            a, b = (int(x) for x in respuesta.replace(" ", "").split("-"))
        except ValueError:
            print("  -> Formato: mínimo-máximo, por ejemplo 50-200.")
            continue
        if a <= 0 or b <= 0:
            print("  -> Los valores deben ser positivos.")
            continue
        return (min(a, b), max(a, b))


def preguntar_lista(pregunta, por_defecto):
    respuesta = input(f"{pregunta} [{', '.join(por_defecto)}]: ").strip()
    if not respuesta:
        return por_defecto
    elementos = [x.strip() for x in respuesta.split(",") if x.strip()]
    return elementos or por_defecto


# ---------------------------------------------------------------------------
# Las 10 preguntas
# ---------------------------------------------------------------------------

def hacer_preguntas():
    print("=" * 60)
    print(" GENERADOR DE DATOS DE CASAS Y CIUDADES")
    print(" Pulsa Enter para aceptar el valor entre corchetes.")
    print("=" * 60)

    config = {}
    config["archivo"] = preguntar_texto(
        "1. Nombre del archivo CSV (sin .csv)", "casas")
    config["num_casas"] = preguntar_entero(
        "2. ¿Cuántas casas quieres generar?", 200, minimo=1, maximo=1_000_000)
    config["ciudades"] = preguntar_lista(
        "3. Ciudades separadas por comas", ["Madrid", "Barcelona", "Valencia"])
    config["num_barrios"] = preguntar_entero(
        "4. ¿Cuántos barrios por ciudad?", 4, minimo=1, maximo=50)
    config["m2"] = preguntar_rango(
        "5. Rango de metros cuadrados (min-max)", (40, 250))
    config["habitaciones"] = preguntar_rango(
        "6. Rango de habitaciones (min-max)", (1, 5))
    config["precio_m2"] = preguntar_entero(
        "7. Precio medio por m² en euros", 2500, minimo=1)
    config["variacion"] = preguntar_entero(
        "8. Variación máxima del precio entre barrios (%)", 40, minimo=0, maximo=90)
    config["revalorizacion"] = preguntar_entero(
        "9. Revalorización media anual respecto al precio previo (%)", 4,
        minimo=-50, maximo=100)
    config["semilla"] = preguntar_entero(
        "10. Semilla aleatoria (0 = datos distintos cada vez)", 0, minimo=0)
    return config


# ---------------------------------------------------------------------------
# Generación de datos
# ---------------------------------------------------------------------------

NOMBRES_BARRIO = [
    "Centro", "Norte", "Sur", "Este", "Oeste", "Casco Antiguo", "Ensanche",
    "Puerto", "Universidad", "Estación", "Jardines", "Las Lomas", "El Prado",
    "San José", "La Florida", "Río", "Mirador", "Industrial", "Las Torres",
    "Santa Ana",
]

TIPOS = ["Piso", "Ático", "Dúplex", "Chalet", "Estudio", "Adosado"]
ESTADOS = ["A reformar", "Buen estado", "Reformado", "Obra nueva"]
FACTOR_ESTADO = {"A reformar": 0.80, "Buen estado": 1.00,
                 "Reformado": 1.10, "Obra nueva": 1.25}
FACTOR_TIPO = {"Piso": 1.00, "Ático": 1.20, "Dúplex": 1.10,
               "Chalet": 1.30, "Estudio": 0.95, "Adosado": 1.05}


def crear_barrios(ciudades, num_barrios, variacion):
    """Asigna a cada barrio de cada ciudad un multiplicador de precio."""
    barrios = {}
    for ciudad in ciudades:
        # Cada ciudad tiene su propio nivel de precios (±25 %).
        factor_ciudad = random.uniform(0.75, 1.25)
        nombres = random.sample(NOMBRES_BARRIO, min(num_barrios, len(NOMBRES_BARRIO)))
        # Si piden más barrios que nombres, se numeran.
        while len(nombres) < num_barrios:
            nombres.append(f"Barrio {len(nombres) + 1}")
        barrios[ciudad] = {
            nombre: factor_ciudad * random.uniform(1 - variacion / 100,
                                                   1 + variacion / 100)
            for nombre in nombres
        }
    return barrios


def generar_casa(id_casa, config, barrios):
    ciudad = random.choice(config["ciudades"])
    barrio = random.choice(list(barrios[ciudad]))
    factor_barrio = barrios[ciudad][barrio]

    m2_min, m2_max = config["m2"]
    hab_min, hab_max = config["habitaciones"]

    # Los m² siguen una distribución triangular (más casas medianas).
    m2 = round(random.triangular(m2_min, m2_max, (m2_min + m2_max) / 2))

    # Las habitaciones dependen de los m² (más grande -> más habitaciones).
    proporcion = (m2 - m2_min) / max(1, m2_max - m2_min)
    habitaciones = round(hab_min + proporcion * (hab_max - hab_min)
                         + random.uniform(-1, 1))
    habitaciones = max(hab_min, min(hab_max, habitaciones))
    banos = max(1, min(habitaciones, round(habitaciones / 2 + random.uniform(-0.5, 0.7))))

    tipo = "Estudio" if habitaciones <= 1 and m2 < 60 else random.choice(TIPOS[:4] + TIPOS[5:])
    estado = random.choice(ESTADOS)
    anio = 2026 if estado == "Obra nueva" else random.randint(1950, 2024)
    planta = 0 if tipo in ("Chalet", "Adosado") else random.randint(0, 12)
    ascensor = "Sí" if planta > 2 or (planta > 0 and random.random() < 0.6) else "No"
    garaje = "Sí" if random.random() < 0.35 else "No"
    terraza = "Sí" if tipo == "Ático" or random.random() < 0.4 else "No"

    # Precio actual
    precio_m2 = (config["precio_m2"] * factor_barrio * FACTOR_ESTADO[estado]
                 * FACTOR_TIPO[tipo] * random.uniform(0.9, 1.1))
    if garaje == "Sí":
        precio_m2 *= 1.05
    precio = round(m2 * precio_m2, -2)

    # Precio previo: lo que costó en su última venta, hace X años.
    anios_desde_venta = random.randint(1, 15)
    revalorizacion = config["revalorizacion"] / 100 + random.uniform(-0.02, 0.02)
    precio_previo = round(precio / ((1 + revalorizacion) ** anios_desde_venta), -2)
    variacion_pct = round((precio - precio_previo) / precio_previo * 100, 2)

    return {
        "id": id_casa,
        "ciudad": ciudad,
        "barrio": barrio,
        "tipo": tipo,
        "metros_cuadrados": m2,
        "habitaciones": habitaciones,
        "banos": banos,
        "planta": planta,
        "ascensor": ascensor,
        "garaje": garaje,
        "terraza": terraza,
        "estado": estado,
        "anio_construccion": anio,
        "anio_venta_previa": 2026 - anios_desde_venta,
        "precio_previo": int(precio_previo),
        "precio": int(precio),
        "precio_m2": round(precio / m2, 2),
        "variacion_precio_pct": variacion_pct,
    }


# ---------------------------------------------------------------------------
# Estadísticas
# ---------------------------------------------------------------------------

def resumen_grupo(casas):
    precios = [c["precio"] for c in casas]
    m2 = [c["metros_cuadrados"] for c in casas]
    return {
        "num_casas": len(casas),
        "m2_medio": round(statistics.mean(m2), 1),
        "habitaciones_media": round(statistics.mean(c["habitaciones"] for c in casas), 2),
        "precio_medio": round(statistics.mean(precios)),
        "precio_mediana": round(statistics.median(precios)),
        "precio_min": min(precios),
        "precio_max": max(precios),
        "desviacion_precio": round(statistics.pstdev(precios)),
        "precio_m2_medio": round(statistics.mean(c["precio_m2"] for c in casas), 2),
        "precio_previo_medio": round(statistics.mean(c["precio_previo"] for c in casas)),
        "variacion_media_pct": round(statistics.mean(c["variacion_precio_pct"] for c in casas), 2),
    }


def calcular_resumen(casas):
    filas = []
    grupos = {}
    for casa in casas:
        grupos.setdefault((casa["ciudad"], casa["barrio"]), []).append(casa)
        grupos.setdefault((casa["ciudad"], "TOTAL CIUDAD"), []).append(casa)

    for (ciudad, barrio) in sorted(grupos, key=lambda k: (k[0], k[1] == "TOTAL CIUDAD", k[1])):
        filas.append({"ciudad": ciudad, "barrio": barrio,
                      **resumen_grupo(grupos[(ciudad, barrio)])})

    filas.append({"ciudad": "TODAS", "barrio": "TOTAL GENERAL", **resumen_grupo(casas)})
    return filas


def guardar_csv(nombre, filas):
    # utf-8-sig + ';' para que Excel en español lo abra bien.
    with open(nombre, "w", newline="", encoding="utf-8-sig") as f:
        escritor = csv.DictWriter(f, fieldnames=list(filas[0].keys()), delimiter=";")
        escritor.writeheader()
        escritor.writerows(filas)


# ---------------------------------------------------------------------------
# Programa principal
# ---------------------------------------------------------------------------

def main():
    config = hacer_preguntas()

    if config["semilla"]:
        random.seed(config["semilla"])

    barrios = crear_barrios(config["ciudades"], config["num_barrios"], config["variacion"])
    casas = [generar_casa(i, config, barrios) for i in range(1, config["num_casas"] + 1)]
    resumen = calcular_resumen(casas)

    archivo = config["archivo"].removesuffix(".csv")
    archivo_casas = f"{archivo}.csv"
    archivo_resumen = f"{archivo}_resumen.csv"
    guardar_csv(archivo_casas, casas)
    guardar_csv(archivo_resumen, resumen)

    print("\n" + "=" * 60)
    print(f" {len(casas)} casas guardadas en: {archivo_casas}")
    print(f" Estadísticas guardadas en:    {archivo_resumen}")
    print("=" * 60)
    print(f"{'Ciudad':<15}{'Casas':>7}{'Precio medio':>15}{'€/m² medio':>13}{'m² medio':>10}")
    for fila in resumen:
        if fila["barrio"] in ("TOTAL CIUDAD", "TOTAL GENERAL"):
            print(f"{fila['ciudad']:<15}{fila['num_casas']:>7}"
                  f"{fila['precio_medio']:>14,} €{fila['precio_m2_medio']:>12,.0f} €"
                  f"{fila['m2_medio']:>10}")


if __name__ == "__main__":
    main()
