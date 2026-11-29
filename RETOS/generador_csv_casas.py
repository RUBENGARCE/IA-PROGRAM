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

import csv                                            # para escribir archivos .csv (tablas en texto)
import random                                         # para generar valores al azar
import statistics                                     # para medias, medianas y desviaciones


# ---------------------------------------------------------------------------
# Funciones para preguntar con validación
# ---------------------------------------------------------------------------

def preguntar_texto(pregunta, por_defecto):           # pregunta un texto; si no escribe nada, usa el valor por defecto
    respuesta = input(f"{pregunta} [{por_defecto}]: ").strip()  # muestra la pregunta con el valor por defecto entre corchetes
    return respuesta or por_defecto                   # "or": si respuesta está vacía devuelve por_defecto


def preguntar_entero(pregunta, por_defecto, minimo=None, maximo=None):  # pregunta un número entero con límites opcionales
    while True:                                       # se repite hasta obtener un valor válido
        respuesta = input(f"{pregunta} [{por_defecto}]: ").strip()  # lee la respuesta
        if not respuesta:                             # si pulsó Enter sin escribir...
            return por_defecto                        # ...usamos el valor por defecto
        try:                                          # intentamos convertir a entero
            valor = int(respuesta)                    # si no es un número, salta ValueError
        except ValueError:                            # no era un número...
            print("  -> Escribe un número entero.")   # ...avisamos
            continue                                  # y volvemos a preguntar
        if minimo is not None and valor < minimo:     # si hay mínimo y el valor es menor...
            print(f"  -> Debe ser como mínimo {minimo}.")  # ...avisamos
            continue                                  # y volvemos a preguntar
        if maximo is not None and valor > maximo:     # si hay máximo y el valor es mayor...
            print(f"  -> Debe ser como máximo {maximo}.")  # ...avisamos
            continue                                  # y volvemos a preguntar
        return valor                                  # todo correcto: devolvemos el número


def preguntar_rango(pregunta, por_defecto):           # pregunta un rango "min-max"
    """Pide un rango tipo '50-200' y devuelve (min, max)."""
    texto_defecto = f"{por_defecto[0]}-{por_defecto[1]}"  # convierte la tupla (40, 250) en el texto "40-250"
    while True:                                       # se repite hasta obtener un rango válido
        respuesta = input(f"{pregunta} [{texto_defecto}]: ").strip()  # lee la respuesta
        if not respuesta:                             # si no escribió nada...
            return por_defecto                        # ...usamos el rango por defecto
        try:                                          # intentamos separar los dos números
            a, b = (int(x) for x in respuesta.replace(" ", "").split("-"))  # quita espacios, parte por "-" y convierte cada trozo a entero
        except ValueError:                            # si falla (formato incorrecto)...
            print("  -> Formato: mínimo-máximo, por ejemplo 50-200.")  # ...explicamos el formato
            continue                                  # y volvemos a preguntar
        if a <= 0 or b <= 0:                          # si algún número no es positivo...
            print("  -> Los valores deben ser positivos.")  # ...avisamos
            continue                                  # y volvemos a preguntar
        return (min(a, b), max(a, b))                 # devolvemos (menor, mayor) aunque los escriba al revés


def preguntar_lista(pregunta, por_defecto):           # pregunta una lista separada por comas
    respuesta = input(f"{pregunta} [{', '.join(por_defecto)}]: ").strip()  # join une la lista por defecto en un texto con comas
    if not respuesta:                                 # si no escribió nada...
        return por_defecto                            # ...usamos la lista por defecto
    elementos = [x.strip() for x in respuesta.split(",") if x.strip()]  # parte por comas, limpia espacios y descarta trozos vacíos
    return elementos or por_defecto                   # si al final no queda nada, usamos la lista por defecto


# ---------------------------------------------------------------------------
# Las 10 preguntas
# ---------------------------------------------------------------------------

def hacer_preguntas():                                # hace las 10 preguntas y guarda las respuestas
    print("=" * 60)                                   # línea decorativa
    print(" GENERADOR DE DATOS DE CASAS Y CIUDADES")  # título
    print(" Pulsa Enter para aceptar el valor entre corchetes.")  # instrucción
    print("=" * 60)                                   # línea decorativa

    config = {}                                       # diccionario vacío donde guardaremos la configuración
    config["archivo"] = preguntar_texto(              # pregunta 1: nombre del archivo
        "1. Nombre del archivo CSV (sin .csv)", "casas")
    config["num_casas"] = preguntar_entero(           # pregunta 2: cuántas casas (1 a 1.000.000; el "_" solo ayuda a leer el número)
        "2. ¿Cuántas casas quieres generar?", 200, minimo=1, maximo=1_000_000)
    config["ciudades"] = preguntar_lista(             # pregunta 3: lista de ciudades
        "3. Ciudades separadas por comas", ["Madrid", "Barcelona", "Valencia"])
    config["num_barrios"] = preguntar_entero(         # pregunta 4: barrios por ciudad
        "4. ¿Cuántos barrios por ciudad?", 4, minimo=1, maximo=50)
    config["m2"] = preguntar_rango(                   # pregunta 5: rango de metros cuadrados
        "5. Rango de metros cuadrados (min-max)", (40, 250))
    config["habitaciones"] = preguntar_rango(         # pregunta 6: rango de habitaciones
        "6. Rango de habitaciones (min-max)", (1, 5))
    config["precio_m2"] = preguntar_entero(           # pregunta 7: precio medio por metro cuadrado
        "7. Precio medio por m² en euros", 2500, minimo=1)
    config["variacion"] = preguntar_entero(           # pregunta 8: cuánto pueden variar los precios entre barrios
        "8. Variación máxima del precio entre barrios (%)", 40, minimo=0, maximo=90)
    config["revalorizacion"] = preguntar_entero(      # pregunta 9: cuánto sube el precio cada año
        "9. Revalorización media anual respecto al precio previo (%)", 4,
        minimo=-50, maximo=100)
    config["semilla"] = preguntar_entero(             # pregunta 10: semilla (mismo número = mismos datos aleatorios)
        "10. Semilla aleatoria (0 = datos distintos cada vez)", 0, minimo=0)
    return config                                     # devolvemos todas las respuestas


# ---------------------------------------------------------------------------
# Generación de datos
# ---------------------------------------------------------------------------

NOMBRES_BARRIO = [                                    # lista de nombres posibles para los barrios
    "Centro", "Norte", "Sur", "Este", "Oeste", "Casco Antiguo", "Ensanche",
    "Puerto", "Universidad", "Estación", "Jardines", "Las Lomas", "El Prado",
    "San José", "La Florida", "Río", "Mirador", "Industrial", "Las Torres",
    "Santa Ana",
]                                                     # 20 nombres en total

TIPOS = ["Piso", "Ático", "Dúplex", "Chalet", "Estudio", "Adosado"]  # tipos de vivienda
ESTADOS = ["A reformar", "Buen estado", "Reformado", "Obra nueva"]   # estados de conservación
FACTOR_ESTADO = {"A reformar": 0.80, "Buen estado": 1.00,            # multiplicador de precio según el estado
                 "Reformado": 1.10, "Obra nueva": 1.25}              # (0.80 = 20 % más barato; 1.25 = 25 % más caro)
FACTOR_TIPO = {"Piso": 1.00, "Ático": 1.20, "Dúplex": 1.10,          # multiplicador de precio según el tipo
               "Chalet": 1.30, "Estudio": 0.95, "Adosado": 1.05}


def crear_barrios(ciudades, num_barrios, variacion):  # crea los barrios de cada ciudad con su "nivel de precio"
    """Asigna a cada barrio de cada ciudad un multiplicador de precio."""
    barrios = {}                                      # diccionario: ciudad -> {barrio: multiplicador}
    for ciudad in ciudades:                           # recorremos cada ciudad
        # Cada ciudad tiene su propio nivel de precios (±25 %).
        factor_ciudad = random.uniform(0.75, 1.25)    # número decimal al azar entre 0.75 y 1.25
        nombres = random.sample(NOMBRES_BARRIO, min(num_barrios, len(NOMBRES_BARRIO)))  # elige nombres distintos al azar (como mucho 20)
        # Si piden más barrios que nombres, se numeran.
        while len(nombres) < num_barrios:             # mientras falten barrios...
            nombres.append(f"Barrio {len(nombres) + 1}")  # ...añadimos "Barrio 21", "Barrio 22", etc.
        barrios[ciudad] = {                           # para esta ciudad creamos un diccionario barrio -> multiplicador
            nombre: factor_ciudad * random.uniform(1 - variacion / 100,  # nivel de la ciudad × variación al azar del barrio
                                                   1 + variacion / 100)  # (con 40 %: entre 0.60 y 1.40)
            for nombre in nombres                     # se repite para cada nombre de barrio
        }
    return barrios                                    # devolvemos todos los barrios


def generar_casa(id_casa, config, barrios):           # crea UNA casa con datos aleatorios pero coherentes
    ciudad = random.choice(config["ciudades"])        # ciudad al azar
    barrio = random.choice(list(barrios[ciudad]))     # barrio al azar de esa ciudad
    factor_barrio = barrios[ciudad][barrio]           # multiplicador de precio de ese barrio

    m2_min, m2_max = config["m2"]                     # separa el rango de m² en mínimo y máximo
    hab_min, hab_max = config["habitaciones"]         # separa el rango de habitaciones en mínimo y máximo

    # Los m² siguen una distribución triangular (más casas medianas).
    m2 = round(random.triangular(m2_min, m2_max, (m2_min + m2_max) / 2))  # al azar, pero con más probabilidad cerca del centro

    # Las habitaciones dependen de los m² (más grande -> más habitaciones).
    proporcion = (m2 - m2_min) / max(1, m2_max - m2_min)  # 0 si es la casa más pequeña, 1 si es la más grande (max evita dividir entre 0)
    habitaciones = round(hab_min + proporcion * (hab_max - hab_min)  # habitaciones según el tamaño...
                         + random.uniform(-1, 1))     # ...más o menos 1 al azar
    habitaciones = max(hab_min, min(hab_max, habitaciones))  # nos aseguramos de que quede dentro del rango
    banos = max(1, min(habitaciones, round(habitaciones / 2 + random.uniform(-0.5, 0.7))))  # baños ≈ mitad de habitaciones, mínimo 1 y nunca más que habitaciones

    tipo = "Estudio" if habitaciones <= 1 and m2 < 60 else random.choice(TIPOS[:4] + TIPOS[5:])  # pequeña -> Estudio; si no, cualquier tipo salvo Estudio
    estado = random.choice(ESTADOS)                   # estado de conservación al azar
    anio = 2026 if estado == "Obra nueva" else random.randint(1950, 2024)  # obra nueva = 2026; si no, un año entre 1950 y 2024
    planta = 0 if tipo in ("Chalet", "Adosado") else random.randint(0, 12)  # chalets y adosados en planta 0; el resto entre 0 y 12
    ascensor = "Sí" if planta > 2 or (planta > 0 and random.random() < 0.6) else "No"  # desde la 3ª siempre; plantas 1-2 con 60 % de probabilidad
    garaje = "Sí" if random.random() < 0.35 else "No"  # 35 % de probabilidad de tener garaje
    terraza = "Sí" if tipo == "Ático" or random.random() < 0.4 else "No"  # los áticos siempre; el resto con 40 % de probabilidad

    # Precio actual
    precio_m2 = (config["precio_m2"] * factor_barrio * FACTOR_ESTADO[estado]  # precio base × barrio × estado...
                 * FACTOR_TIPO[tipo] * random.uniform(0.9, 1.1))  # ...× tipo × un ±10 % al azar
    if garaje == "Sí":                                # si tiene garaje...
        precio_m2 *= 1.05                             # ...el m² sube un 5 %
    precio = round(m2 * precio_m2, -2)                # precio total redondeado a centenas (-2 = redondear a las centenas)

    # Precio previo: lo que costó en su última venta, hace X años.
    anios_desde_venta = random.randint(1, 15)         # se vendió por última vez hace entre 1 y 15 años
    revalorizacion = config["revalorizacion"] / 100 + random.uniform(-0.02, 0.02)  # % anual (4 % -> 0.04) ± 2 puntos al azar
    precio_previo = round(precio / ((1 + revalorizacion) ** anios_desde_venta), -2)  # "deshacemos" la subida anual compuesta para saber lo que costaba
    variacion_pct = round((precio - precio_previo) / precio_previo * 100, 2)  # cuánto ha subido en % desde entonces

    return {                                          # devolvemos la casa como diccionario (cada clave será una columna del CSV)
        "id": id_casa,                                # número identificador
        "ciudad": ciudad,                             # ciudad
        "barrio": barrio,                             # barrio
        "tipo": tipo,                                 # tipo de vivienda
        "metros_cuadrados": m2,                       # superficie
        "habitaciones": habitaciones,                 # nº de habitaciones
        "banos": banos,                               # nº de baños
        "planta": planta,                             # planta
        "ascensor": ascensor,                         # ¿tiene ascensor?
        "garaje": garaje,                             # ¿tiene garaje?
        "terraza": terraza,                           # ¿tiene terraza?
        "estado": estado,                             # estado de conservación
        "anio_construccion": anio,                    # año de construcción
        "anio_venta_previa": 2026 - anios_desde_venta,  # año en que se vendió la última vez
        "precio_previo": int(precio_previo),          # precio de la última venta (int = sin decimales)
        "precio": int(precio),                        # precio actual
        "precio_m2": round(precio / m2, 2),           # precio por metro cuadrado con 2 decimales
        "variacion_precio_pct": variacion_pct,        # subida (o bajada) en %
    }


# ---------------------------------------------------------------------------
# Estadísticas
# ---------------------------------------------------------------------------

def resumen_grupo(casas):                             # calcula estadísticas de un grupo de casas
    precios = [c["precio"] for c in casas]            # lista con el precio de cada casa
    m2 = [c["metros_cuadrados"] for c in casas]       # lista con los m² de cada casa
    return {                                          # devolvemos un diccionario con las estadísticas
        "num_casas": len(casas),                      # cuántas casas hay
        "m2_medio": round(statistics.mean(m2), 1),    # media de m² con 1 decimal
        "habitaciones_media": round(statistics.mean(c["habitaciones"] for c in casas), 2),  # media de habitaciones
        "precio_medio": round(statistics.mean(precios)),  # precio medio
        "precio_mediana": round(statistics.median(precios)),  # mediana: el precio que queda justo en el centro al ordenarlos
        "precio_min": min(precios),                   # precio más bajo
        "precio_max": max(precios),                   # precio más alto
        "desviacion_precio": round(statistics.pstdev(precios)),  # desviación típica: cuánto se alejan los precios de la media
        "precio_m2_medio": round(statistics.mean(c["precio_m2"] for c in casas), 2),  # media del precio por m²
        "precio_previo_medio": round(statistics.mean(c["precio_previo"] for c in casas)),  # media del precio previo
        "variacion_media_pct": round(statistics.mean(c["variacion_precio_pct"] for c in casas), 2),  # subida media en %
    }


def calcular_resumen(casas):                          # agrupa las casas por ciudad y barrio y calcula su resumen
    filas = []                                        # lista de filas del CSV de resumen
    grupos = {}                                       # diccionario: (ciudad, barrio) -> lista de casas
    for casa in casas:                                # recorremos cada casa
        grupos.setdefault((casa["ciudad"], casa["barrio"]), []).append(casa)  # la añadimos a su grupo (lo crea vacío si no existe)
        grupos.setdefault((casa["ciudad"], "TOTAL CIUDAD"), []).append(casa)  # y también al grupo "total" de su ciudad

    for (ciudad, barrio) in sorted(grupos, key=lambda k: (k[0], k[1] == "TOTAL CIUDAD", k[1])):  # ordena por ciudad, con el TOTAL al final de cada ciudad
        filas.append({"ciudad": ciudad, "barrio": barrio,  # crea la fila con ciudad y barrio...
                      **resumen_grupo(grupos[(ciudad, barrio)])})  # ...y "desempaqueta" (**) las estadísticas en la misma fila

    filas.append({"ciudad": "TODAS", "barrio": "TOTAL GENERAL", **resumen_grupo(casas)})  # última fila: todas las casas juntas
    return filas                                      # devolvemos la tabla de resumen


def guardar_csv(nombre, filas):                       # guarda una lista de diccionarios en un archivo CSV
    # utf-8-sig + ';' para que Excel en español lo abra bien.
    with open(nombre, "w", newline="", encoding="utf-8-sig") as f:  # abre el archivo para escribir ("with" lo cierra solo al terminar)
        escritor = csv.DictWriter(f, fieldnames=list(filas[0].keys()), delimiter=";")  # escritor que usa las claves del 1er diccionario como columnas
        escritor.writeheader()                        # escribe la fila de títulos
        escritor.writerows(filas)                     # escribe todas las filas de datos


# ---------------------------------------------------------------------------
# Programa principal
# ---------------------------------------------------------------------------

def main():                                           # función principal
    config = hacer_preguntas()                        # 1) preguntamos la configuración

    if config["semilla"]:                             # si la semilla no es 0...
        random.seed(config["semilla"])                # ...la fijamos para que los datos salgan siempre iguales

    barrios = crear_barrios(config["ciudades"], config["num_barrios"], config["variacion"])  # 2) creamos los barrios
    casas = [generar_casa(i, config, barrios) for i in range(1, config["num_casas"] + 1)]   # 3) generamos todas las casas (id 1, 2, 3...)
    resumen = calcular_resumen(casas)                 # 4) calculamos las estadísticas

    archivo = config["archivo"].removesuffix(".csv")  # quitamos ".csv" del nombre por si el usuario lo escribió
    archivo_casas = f"{archivo}.csv"                  # nombre del archivo de casas
    archivo_resumen = f"{archivo}_resumen.csv"        # nombre del archivo de resumen
    guardar_csv(archivo_casas, casas)                 # 5) guardamos las casas
    guardar_csv(archivo_resumen, resumen)             # 6) guardamos el resumen

    print("\n" + "=" * 60)                            # línea decorativa
    print(f" {len(casas)} casas guardadas en: {archivo_casas}")  # avisamos de dónde se guardaron las casas
    print(f" Estadísticas guardadas en:    {archivo_resumen}")   # y el resumen
    print("=" * 60)                                   # línea decorativa
    print(f"{'Ciudad':<15}{'Casas':>7}{'Precio medio':>15}{'€/m² medio':>13}{'m² medio':>10}")  # cabecera de tabla (:<15 = alinear a la izquierda en 15 espacios, :>7 = a la derecha en 7)
    for fila in resumen:                              # recorremos las filas del resumen
        if fila["barrio"] in ("TOTAL CIUDAD", "TOTAL GENERAL"):  # solo mostramos los totales
            print(f"{fila['ciudad']:<15}{fila['num_casas']:>7}"  # ciudad y nº de casas
                  f"{fila['precio_medio']:>14,} €{fila['precio_m2_medio']:>12,.0f} €"  # precio medio y €/m² (con separador de miles)
                  f"{fila['m2_medio']:>10}")          # m² medios


if __name__ == "__main__":                            # solo se cumple si ejecutas este archivo directamente
    main()                                            # arranca el programa
