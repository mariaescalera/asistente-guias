import os
from dotenv import load_dotenv
load_dotenv() #para leer variables de .env

PROVIDER = os.getenv("PROVIDER", "gemini").lower()

#carpetas del proyecto
CARPETA_DOCS = "docs"
RUTA_INDICE = os.path.join("indice", "vectores.json")

def get_llm():
    """Devuelve el modelo de lenguaje que razona y responde."""
    if PROVIDER == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
