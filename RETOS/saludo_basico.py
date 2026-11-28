# ======================================================================
# RETOS/saludo_basico.py  ->  Saludo básico
# Pide el nombre, saluda y espera 5 segundos antes de cerrar.
# Su versión ampliada es saludo_avanzado_con_menu.py.
# ======================================================================

import time

nombre = input("¿Cómo te llamas? ")
print(f"Hola {nombre}, es tarde y tienes que ir a dormir.")
print("Adiós")
time.sleep(5)
