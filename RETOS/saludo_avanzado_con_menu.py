# ======================================================================
# RETOS/saludo_avanzado_con_menu.py  ->  Saludo avanzado (mejora de saludo_basico.py)
# Saluda según la hora, valida nombre y edad, muestra datos curiosos
# y ofrece un menú (fecha, frase motivadora, chiste, nombre al revés).
# ======================================================================

"""Saludo mejorado: saluda según la hora, calcula datos curiosos y ofrece un pequeño menú."""

import random                                         # para elegir frases y chistes al azar
import time                                           # para la cuenta atrás de la despedida
from datetime import date, datetime                   # date = fechas (día/mes/año); datetime = fecha + hora

FRASES_MOTIVADORAS = [                                # lista de frases (constante en MAYÚSCULAS)
    "Cada día es una nueva oportunidad.",             # frase 1
    "El que la sigue, la consigue.",                  # frase 2
    "Programar es pensar en voz alta con el ordenador.",  # frase 3
    "Los errores son la mejor forma de aprender.",    # frase 4
    "Hoy es un buen día para aprender algo nuevo.",   # frase 5
]                                                     # fin de la lista

CHISTES = [                                           # lista de chistes
    "¿Por qué los programadores confunden Halloween con Navidad? Porque OCT 31 == DEC 25.",  # chiste 1
    "Hay 10 tipos de personas: las que entienden binario y las que no.",  # chiste 2
    "¿Qué le dice un bit a otro? Nos vemos en el bus.",  # chiste 3
]                                                     # fin de la lista

DIAS_SEMANA = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]  # posición 0 = lunes ... 6 = domingo


def pedir_nombre():                                   # función que pide el nombre
    """Pide el nombre hasta que sea válido (solo letras y espacios)."""
    while True:                                       # se repite hasta que el nombre sea válido
        nombre = input("¿Cómo te llamas? ").strip()   # lee el nombre y quita espacios al principio y al final
        if nombre and all(c.isalpha() or c.isspace() for c in nombre):  # no vacío y cada carácter es letra o espacio
            return nombre.title()                     # lo devolvemos con la primera letra de cada palabra en mayúscula
        print("⚠️  Por favor, escribe un nombre válido (solo letras).")  # si no es válido, avisamos y se repite


def pedir_edad():                                     # función que pide la edad
    """Pide la edad como número entero entre 1 y 120."""
    while True:                                       # se repite hasta que la edad sea válida
        texto = input("¿Cuántos años tienes? ").strip()  # lee la edad como texto
        try:                                          # intentamos convertirla a número
            edad = int(texto)                         # si el texto no es un número, aquí salta ValueError
            if 1 <= edad <= 120:                      # ¿está en un rango razonable?
                return edad                           # sí: la devolvemos
            print("⚠️  La edad debe estar entre 1 y 120.")  # no: avisamos
        except ValueError:                            # si no se pudo convertir a número...
            print("⚠️  Escribe un número, por favor.")  # ...avisamos y se repite


def saludo_segun_hora(nombre):                        # función que crea un saludo según la hora
    """Devuelve un saludo distinto según la hora del día."""
    hora = datetime.now().hour                        # hora actual (0 a 23)
    if 6 <= hora < 12:                                # de 6:00 a 11:59
        return f"¡Buenos días, {nombre}! ☀️"          # saludo de mañana
    if 12 <= hora < 20:                               # de 12:00 a 19:59
        return f"¡Buenas tardes, {nombre}! 🌤️"        # saludo de tarde
    if 20 <= hora < 23:                               # de 20:00 a 22:59
        return f"¡Buenas noches, {nombre}! 🌙"        # saludo de noche
    return f"Hola {nombre}, es muy tarde y tienes que ir a dormir. 😴"  # resto (23:00 a 5:59): madrugada


def datos_curiosos(edad):                             # función que muestra cálculos a partir de la edad
    """Muestra algunos cálculos curiosos a partir de la edad."""
    anio_nacimiento = date.today().year - edad        # año actual menos la edad = año aproximado de nacimiento
    print(f"\n📅 Naciste aproximadamente en {anio_nacimiento}.")  # lo mostramos
    print(f"🫀 Has vivido unos {edad * 365:,} días ({edad * 365 * 24:,} horas).".replace(",", "."))  # ":," pone separador de miles (coma) y .replace lo cambia a punto, al estilo español
    if edad < 18:                                     # si es menor de edad...
        print(f"🎓 Te faltan {18 - edad} años para ser mayor de edad.")  # ...cuántos años le faltan
    else:                                             # si es mayor de edad...
        print(f"✅ Eres mayor de edad desde hace {edad - 18} años.")  # ...desde hace cuánto
    print(f"🎂 Cumplirás 100 años en {anio_nacimiento + 100}.")  # año en el que cumplirá 100


def mostrar_menu(nombre):                             # función con el menú de opciones
    """Menú interactivo con varias opciones."""
    while True:                                       # el menú se repite hasta elegir "Salir"
        print("\n" + "=" * 40)                        # línea de 40 signos "=" (multiplicar un texto lo repite)
        print(f"  ¿Qué quieres hacer, {nombre}?")     # pregunta personalizada
        print("=" * 40)                               # otra línea decorativa
        print("  1. Ver la fecha y hora")             # opción 1
        print("  2. Escuchar una frase motivadora")   # opción 2
        print("  3. Escuchar un chiste")              # opción 3
        print("  4. Ver tu nombre al revés")          # opción 4
        print("  5. Salir")                           # opción 5
        opcion = input("Elige una opción (1-5): ").strip()  # lee la opción elegida

        if opcion == "1":                             # opción 1: fecha y hora
            ahora = datetime.now()                    # fecha y hora actuales
            dia = DIAS_SEMANA[ahora.weekday()]        # weekday() da 0 (lunes) a 6 (domingo); lo usamos como posición en la lista
            print(f"\n🕒 Hoy es {dia}, {ahora:%d/%m/%Y} y son las {ahora:%H:%M}.")  # %d/%m/%Y = día/mes/año, %H:%M = hora:minutos
        elif opcion == "2":                           # opción 2: frase motivadora
            print(f"\n💡 {random.choice(FRASES_MOTIVADORAS)}")  # elige una frase al azar
        elif opcion == "3":                           # opción 3: chiste
            print(f"\n😂 {random.choice(CHISTES)}")   # elige un chiste al azar
        elif opcion == "4":                           # opción 4: nombre al revés
            print(f"\n🔄 Tu nombre al revés es: {nombre[::-1]}")  # [::-1] recorre el texto de atrás hacia delante
        elif opcion == "5":                           # opción 5: salir
            return                                    # salimos de la función (y del menú)
        else:                                         # cualquier otra cosa
            print("⚠️  Opción no válida, prueba otra vez.")  # avisamos y el menú se repite


def despedida(nombre):                                # función de despedida
    """Despedida con cuenta atrás."""
    print(f"\n¡Adiós, {nombre}! Que tengas un gran día. 👋")  # mensaje de despedida
    for segundos in range(5, 0, -1):                  # cuenta 5, 4, 3, 2, 1 (empieza en 5, para antes de 0, baja de 1 en 1)
        print(f"Cerrando en {segundos}...", end="\r") # end="\r" vuelve al principio de la línea, así el número se sobrescribe
        time.sleep(1)                                 # espera 1 segundo
    print(" " * 20)                                   # imprime 20 espacios para borrar el texto de la cuenta atrás


def main():                                           # función principal: orden en que pasa todo
    print("🌟 Bienvenido al Saludo Mejorado 🌟\n")    # bienvenida
    nombre = pedir_nombre()                           # 1) pedimos el nombre
    print(saludo_segun_hora(nombre))                  # 2) saludamos según la hora
    edad = pedir_edad()                               # 3) pedimos la edad
    datos_curiosos(edad)                              # 4) mostramos datos curiosos
    mostrar_menu(nombre)                              # 5) mostramos el menú
    despedida(nombre)                                 # 6) nos despedimos


if __name__ == "__main__":                            # solo se cumple si ejecutas este archivo directamente
    main()                                            # arranca el programa
