import os
import sys
import time #porque en Gemini tengo un limite de fragmentos por minuto y no los puedo enviar todos simultaneamente
#por eso los envio en lotes esperando un minuto entre ellos

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from langchain_core.vectorstores import InMemoryVectorStore
from config import CARPETA_DOCS, RUTA_INDICE, get_embeddings

def cargar_documentos(carpeta: str) -> list[Document]:
    """Lee cada archivo y devuelve una lista de Documents con su texto
    y de dónde viene (archivo y página), para poder citar la fuente."""
    documentos = []
    for nombre in sorted(os.listdir(carpeta)):
        ruta = os.path.join(carpeta, nombre)
        if nombre.lower().endswith(".pdf"):
            lector = PdfReader(ruta)
            for num_pagina, pagina in enumerate(lector.pages, start=1):
                texto = pagina.extract_text() or ""
                if texto.strip():
                    documentos.append(
                        Document(page_content=texto, metadata={"fuente": nombre, "pagina": num_pagina})
                    )
        elif nombre.lower().endswith((".txt", ".md")) and nombre != "README.md":
            with open(ruta, encoding="utf-8") as f:
                documentos.append(Document(page_content=f.read(), metadata={"fuente": nombre, "pagina": None}))
    return documentos

def main():
    documentos = cargar_documentos(CARPETA_DOCS)
    if not documentos:
        documentos = cargar_documentos(CARPETA_DOCS)
    if not documentos:
        sys.exit(f"No hay documentos en '{CARPETA_DOCS}/'. Añade algún PDF y vuelve a ejecutar.")
    print(f"{len(documentos)} páginas leídas")
# son trozos de 2000 caracteres para no cortar una idea por la mitad por eso tambien un overlap de 150
    troceador = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=200)
    fragmentos = troceador.split_documents(documentos)
     
    print("Calculando embeddings...")
    almacen = InMemoryVectorStore(embedding=get_embeddings())
    LOTE = 90  # el plan gratuito permite 100 fragmentos por minuto
    for i in range(0, len(fragmentos), LOTE):
        almacen.add_documents(fragmentos[i:i + LOTE])
        print(f"  {min(i + LOTE, len(fragmentos))}/{len(fragmentos)} fragmentos")
        if i + LOTE < len(fragmentos):
            time.sleep(61)  # espero un minuto para no pasar el límite

    os.makedirs(os.path.dirname(RUTA_INDICE), exist_ok=True)
    almacen.dump(RUTA_INDICE)
    print(f"Índice guardado en {RUTA_INDICE}")

if __name__ == "__main__":
    main()
    
