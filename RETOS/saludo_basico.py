# ======================================================================
# RETOS/saludo_basico.py  ->  Saludo básico
# Pide el nombre, saluda y espera 5 segundos antes de cerrar.
# Su versión ampliada es saludo_avanzado_con_menu.py.
# ======================================================================

import time                                           # librería para trabajar con el tiempo (aquí, para esperar)

nombre = input("¿Cómo te llamas? ")                   # pregunta el nombre y lo guarda en la variable "nombre"
print(f"Hola {nombre}, es tarde y tienes que ir a dormir.")  # f-string: mete el valor de {nombre} dentro del texto
print("Adiós")                                        # despedida
time.sleep(5)                                         # el programa se queda quieto 5 segundos antes de terminar
