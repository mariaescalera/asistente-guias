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
        return ChatGoogleGenerativeAI(model=os.getenv("GEMINI_MODEL", "gemini-flash-latest"),
            temperature=0,  # para que las respuestas sena lo más estables posible
        )
    if PROVIDER == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(model=os.getenv("OLLAMA_MODEL", "qwen3:8b"), temperature=0)
    raise ValueError(f"PROVIDER desconocido: {PROVIDER!r}")

def get_embeddings():   
    """Devuelve el modelo que convierte texto en vectores para buscar por significado."""
    if PROVIDER == "gemini":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
        return GoogleGenerativeAIEmbeddings(
            model=os.getenv("GEMINI_EMBEDDINGS", "gemini-embedding-001")
        )
    if PROVIDER == "ollama":
        from langchain_ollama import OllamaEmbeddings

        return OllamaEmbeddings(model=os.getenv("OLLAMA_EMBEDDINGS", "nomic-embed-text"))
    raise ValueError(f"PROVIDER desconocido: {PROVIDER!r}")
