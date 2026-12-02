import os 
import sys

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.vectorstores import InMemoryVectorStore
from langgraph.checkpoint.memory import InMemorySaver #para que recuerde lo anterior y la pregunta no empiece de cero
from config import RUTA_INDICE, get_embeddings, get_llm
#hay que especificar que no tenga alucinaciones o invente y cite la fuente
SYSTEM_PROMPT= """Eres un asistente de apoyo para profesionales sanitarios.
Respondes preguntas basándote ÚNICAMENTE en las guías clínicas disponibles.
Reglas:
- Para cualquier pregunta clínica, usa siempre la herramienta `buscar_en_guias` antes de responder.
- Si la información no aparece en las guías, dilo claramente. No inventes nada.
- Cita las fuentes al final de cada respuesta con el formato [documento, pág. X].
- Responde en el idioma de la pregunta, de forma clara y concisa.
- La decisión clínica final siempre la toma el profesional
- Si te preguntan qué documentos tienes, usa `listar_documentos`
- Si te piden el IMC, usa `calcular_imc`"""

_almacen = None

def get_almacen() -> InMemoryVectorStore:
    """Carga el índice creado por ingest.py solo la primera vez"""
    global _almacen
    if _almacen is None:
        if not os.path.exists(RUTA_INDICE):
            sys.exit("No existe el índice. Ejecuta primero: python ingest.py")
        _almacen = InMemoryVectorStore.load(RUTA_INDICE, embedding=get_embeddings())
    return _almacen


@tool #convierte la función en una herramienta
def buscar_en_guias(consulta: str) -> str:
    """Busca en las guías clínicas los fragmentos más relevantes para una consulta.
    Devuelve el texto de cada fragmento junto con su documento y página."""
    resultados = get_almacen().similarity_search(consulta, k=4)
    if not resultados:
        return "No se encontró información relevante en las guías."
    bloques = []
    for doc in resultados:
        pagina = doc.metadata.get("pagina")
        fuente = doc.metadata["fuente"] + (f", pág. {pagina}" if pagina else "")
        bloques.append(f"[{fuente}]\n{doc.page_content}")
    return "\n\n---\n\n".join(bloques)
@tool
def listar_documentos() -> str:
    """Devuelve la lista de guías clínicas disponibles en la base de conocimiento."""
    fuentes = {v["metadata"]["fuente"] for v in get_almacen().store.values()}
    return "\n".join(sorted(fuentes))


@tool
def calcular_imc(peso_kg: float, altura_m: float) -> str:
    """Calcula el índice de masa corporal (IMC) a partir del peso en kg y la altura en metros,
    y lo clasifica según las categorías de la OMS para adultos."""
    if peso_kg <= 0 or altura_m <= 0:
        return "El peso y la altura deben ser positivos."
    imc = peso_kg / altura_m**2
    if imc < 18.5:
        categoria = "bajo peso"
    elif imc < 25:
        categoria = "normopeso"
    elif imc < 30:
        categoria = "sobrepeso"
    else:
        categoria = "obesidad"
    return f"IMC = {imc:.1f} kg/m² ({categoria}, clasificación OMS para adultos)"

HERRAMIENTAS = [buscar_en_guias, listar_documentos, calcular_imc]


def crear_agente(llm=None):
    """Construye el agente (un grafo de LangGraph)."""
    return create_agent(
        model=llm or get_llm(),
        tools=HERRAMIENTAS,
        system_prompt=SYSTEM_PROMPT,
        checkpointer=InMemorySaver(), #el agente recuerda mensajes anteriores
    )


def preguntar(agente, pregunta: str, verbose: bool = False, hilo: str = "chat") -> str:
    """Envía una pregunta al agente y devuelve la respuesta final."""
    config = {"configurable": {"thread_id": hilo}}
    respuesta = None
    # stream deja ver cada paso del agente: llamadas a herramientas y respuesta
    for paso in agente.stream({"messages": [("user", pregunta)]}, config, stream_mode="values"):
        ultimo = paso["messages"][-1]
        if verbose and getattr(ultimo, "tool_calls", None):
            for llamada in ultimo.tool_calls:
                print(f"   Usando {llamada['name']}({llamada['args']})")
        respuesta = ultimo
    return respuesta.text


def main():
    verbose = "--verbose" in sys.argv
    get_almacen()  # comprueba que el índice existe antes de empezar
    agente = crear_agente()
    print("Asistente de guías clínicas. Escribe tu pregunta ('salir' para terminar).\n")
    while True:
        try:
            pregunta = input("Tú: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if pregunta.lower() in {"salir", "exit", "quit"}:
            break
        if pregunta:
            print(f"\nAsistente: {preguntar(agente, pregunta, verbose)}\n")


if __name__ == "__main__":
    main()