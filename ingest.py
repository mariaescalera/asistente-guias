import os
import sys

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from config import CARPETA_DOCS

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
# son trozos de 1000 caracteres para no cortar una idea por la mitad por eso tambien un overlap de 150
    troceador = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    fragmentos = troceador.split_documents(documentos)
    #ejemplo de como se ve un fragmento 
    print("\nEjemplo de fragmento:")
    print(fragmentos[0].metadata)
    print(fragmentos[0].page_content)


if __name__ == "__main__":
    main()
    
