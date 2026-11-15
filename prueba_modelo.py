from config import get_llm

llm= get_llm()
respuesta= llm.invoke("Explicame en una frase qué es la diabetes tipo 2")
print(respuesta.text)