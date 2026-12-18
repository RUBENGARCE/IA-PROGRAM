import os
from openai import OpenAI

client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=os.environ["NVIDIA_API_KEY"]
)

modelo = "nvidia/nemotron-3.5-lightning-30b-a3b"

mensajes = [
    {"role": "user", "content": "Explique en una frase qué es la computación en la nube."}
]

print(f"Consultando al modelo {modelo} en la nube de NVIDIA...\n")

try:
    completion = client.chat.completions.create(
        model=modelo,
        messages=mensajes,
        max_tokens=1024
    )
    print("Respuesta del modelo:")
    print(completion.choices[0].message.content)
except Exception as e:
    print(f"Error de conexión: {e}")