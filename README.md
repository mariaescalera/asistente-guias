# Asistente de guías clínicas con IA agéntica

Agente de IA que ayuda a profesionales sanitarios a consultar guías de práctica clínica
sobre diabetes tipo 2. Responde en lenguaje natural, cita el documento y la página
de donde saca cada dato y "dice que no lo sabe" cuando algo no está en las guías.

Hecho con Python, LangChain,LangGraph, RAG y modelos de Gemini.

## Cómo funciona

1. **Indexación (`ingest.py`)**: lee los PDFs de `docs/`, los divide en fragmentos de
   2000 caracteres y convierte cada uno en un embedding.
2. **Agente (`agent.py`)**: ante cada pregunta, el modelo decide si necesita usar una herramienta, la ejecuta, lee el resultado y redacta la respuesta citando las fuentes.

| Herramienta | Qué hace |

 `buscar_en_guias` | Búsqueda semántica en las guías (la parte de recuperación del RAG) 
 `listar_documentos` | Lista las guías disponibles 
`calcular_imc` | Calcula el IMC y lo clasifica según la OMS

## Instalación y uso


python -m venv venv
venv\Scripts\activate      
pip install -r requirements.txt

1. Copia `.env.example` como `.env` y pon tu clave de Gemini (https://aistudio.google.com/apikey)
2. Pon las guías en PDF en `docs/` y crea el índice: `python ingest.py`
3. Lanza el asistente: `python agent.py --verbose`

## Ejemplos de pruebas

| Pregunta | Resultado |
| --- | --- |
¿Qué valor de glucemia en ayunas indica diabetes? | ≥126 mg/dl, citando dos guías con sus páginas 
¿Cuál es el tratamiento del asma? | Busca dos veces con palabras distintas y responde que no está en las guías, sin inventar 


## Decisiones de diseño y lo que aprendí

- **No inventar y citar siempre**: en salud una respuesta sin fuente no sirve. Las
  instrucciones del agente le obligan a buscar antes de responder y a reconocer cuando
  algo no aparece.
- **Tamaño de los fragmentos**: con 3 guías y fragmentos de 1000 caracteres salían 1.643
  fragmentos, más de lo que permite al día la API gratuita. Con fragmentos de 2000 bajé a 773.
- **Límites de la API**: el plan gratuito limita tanto las peticiones como los tokens por
  minuto, así que los embeddings se calculan en lotes de 40 con una pausa entre lotes.
- **Modelo intercambiable**: el modelo se elige en `.env`. Cuando el servidor estaba
  saturado (error 503), cambié a otro modelo sin tocar el código. También puede funcionar
  en local con Ollama, algo relevante cuando los datos sanitarios no deben salir del hospital.
- **Temperatura 0**: respuestas lo más estables y reproducibles posible.

## Limitaciones y mejoras futuras

- Es un apoyo: la decisión clínica es siempre del profesional.
- No lee PDFs escaneados (necesitaría OCR).
- Mejoras posibles: evaluar las respuestas con un conjunto de preguntas de prueba, una
  interfaz web o una herramienta que consulte PubMed.
