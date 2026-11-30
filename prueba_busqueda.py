from langchain_core.vectorstores import InMemoryVectorStore
from config import RUTA_INDICE, get_embeddings

almacen = InMemoryVectorStore.load(RUTA_INDICE, embedding=get_embeddings())

pregunta = input("¿Qué quieres buscar?")
for doc in almacen.similarity_search(pregunta, k=3): #k=3 son los fragmentos que quieres que devuelva la busqueda (Los 3+ parecidos)
    print(doc.metadata)
    print(doc.page_content[:1000])
    print("-" * 40)