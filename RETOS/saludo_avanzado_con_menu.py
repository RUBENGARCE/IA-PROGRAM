# ======================================================================
# RETOS/saludo_avanzado_con_menu.py  ->  Saludo avanzado (mejora de saludo_basico.py)
# Saluda según la hora, valida nombre y edad, muestra datos curiosos
# y ofrece un menú (fecha, frase motivadora, chiste, nombre al revés).
# ======================================================================

"""Saludo mejorado: saluda según la hora, calcula datos curiosos y ofrece un pequeño menú."""

import random
import time
from datetime import date, datetime

FRASES_MOTIVADORAS = [
    "Cada día es una nueva oportunidad.",
    "El que la sigue, la consigue.",
    "Programar es pensar en voz alta con el ordenador.",
    "Los errores son la mejor forma de aprender.",
    "Hoy es un buen día para aprender algo nuevo.",
]

CHISTES = [
    "¿Por qué los programadores confunden Halloween con Navidad? Porque OCT 31 == DEC 25.",
    "Hay 10 tipos de personas: las que entienden binario y las que no.",
    "¿Qué le dice un bit a otro? Nos vemos en el bus.",
]

DIAS_SEMANA = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]


def pedir_nombre():
    """Pide el nombre hasta que sea válido (solo letras y espacios)."""
    while True:
        nombre = input("¿Cómo te llamas? ").strip()
        if nombre and all(c.isalpha() or c.isspace() for c in nombre):
            return nombre.title()
        print("⚠️  Por favor, escribe un nombre válido (solo letras).")


def pedir_edad():
    """Pide la edad como número entero entre 1 y 120."""
    while True:
        texto = input("¿Cuántos años tienes? ").strip()
        try:
            edad = int(texto)
            if 1 <= edad <= 120:
                return edad
            print("⚠️  La edad debe estar entre 1 y 120.")
        except ValueError:
            print("⚠️  Escribe un número, por favor.")


def saludo_segun_hora(nombre):
    """Devuelve un saludo distinto según la hora del día."""
    hora = datetime.now().hour
    if 6 <= hora < 12:
        return f"¡Buenos días, {nombre}! ☀️"
    if 12 <= hora < 20:
        return f"¡Buenas tardes, {nombre}! 🌤️"
    if 20 <= hora < 23:
        return f"¡Buenas noches, {nombre}! 🌙"
    return f"Hola {nombre}, es muy tarde y tienes que ir a dormir. 😴"


def datos_curiosos(edad):
    """Muestra algunos cálculos curiosos a partir de la edad."""
    anio_nacimiento = date.today().year - edad
    print(f"\n📅 Naciste aproximadamente en {anio_nacimiento}.")
    print(f"🫀 Has vivido unos {edad * 365:,} días ({edad * 365 * 24:,} horas).".replace(",", "."))
    if edad < 18:
        print(f"🎓 Te faltan {18 - edad} años para ser mayor de edad.")
    else:
        print(f"✅ Eres mayor de edad desde hace {edad - 18} años.")
    print(f"🎂 Cumplirás 100 años en {anio_nacimiento + 100}.")


def mostrar_menu(nombre):
    """Menú interactivo con varias opciones."""
    while True:
        print("\n" + "=" * 40)
        print(f"  ¿Qué quieres hacer, {nombre}?")
        print("=" * 40)
        print("  1. Ver la fecha y hora")
        print("  2. Escuchar una frase motivadora")
        print("  3. Escuchar un chiste")
        print("  4. Ver tu nombre al revés")
        print("  5. Salir")
        opcion = input("Elige una opción (1-5): ").strip()

        if opcion == "1":
            ahora = datetime.now()
            dia = DIAS_SEMANA[ahora.weekday()]
            print(f"\n🕒 Hoy es {dia}, {ahora:%d/%m/%Y} y son las {ahora:%H:%M}.")
        elif opcion == "2":
            print(f"\n💡 {random.choice(FRASES_MOTIVADORAS)}")
        elif opcion == "3":
            print(f"\n😂 {random.choice(CHISTES)}")
        elif opcion == "4":
            print(f"\n🔄 Tu nombre al revés es: {nombre[::-1]}")
        elif opcion == "5":
            return
        else:
            print("⚠️  Opción no válida, prueba otra vez.")


def despedida(nombre):
    """Despedida con cuenta atrás."""
    print(f"\n¡Adiós, {nombre}! Que tengas un gran día. 👋")
    for segundos in range(5, 0, -1):
        print(f"Cerrando en {segundos}...", end="\r")
        time.sleep(1)
    print(" " * 20)


def main():
    print("🌟 Bienvenido al Saludo Mejorado 🌟\n")
    nombre = pedir_nombre()
    print(saludo_segun_hora(nombre))
    edad = pedir_edad()
    datos_curiosos(edad)
    mostrar_menu(nombre)
    despedida(nombre)


if __name__ == "__main__":
    main()
