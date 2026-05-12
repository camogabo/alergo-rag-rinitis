import os
import gradio as gr

from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate


OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

DOCS_PATH = "docs"
DB_PATH = "chroma_db"


if not OPENAI_API_KEY:
    raise ValueError("No se encontró OPENAI_API_KEY. Configúrala en los Secrets de Hugging Face Spaces.")


def cargar_documentos():
    loader = DirectoryLoader(
        DOCS_PATH,
        glob="**/*.pdf",
        loader_cls=PyPDFLoader
    )

    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.split_documents(documents)

    return chunks


def crear_rag():
    chunks = cargar_documentos()

    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        api_key=OPENAI_API_KEY
    )

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=DB_PATH
    )

    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 4}
    )

    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0,
        api_key=OPENAI_API_KEY
    )

    template = """
    Eres un asistente académico para residentes de Alergia e Inmunología Clínica.

    Usa únicamente la información del contexto para responder la pregunta.
    El contexto puede estar en inglés o español, pero SIEMPRE responde en español.

    Si la información no está en el contexto, responde:
    "No encontré esa información en los documentos proporcionados."

    Responde de forma clara, estructurada y útil para estudiar para exámenes.

    Contexto:
    {context}

    Pregunta:
    {question}

    Respuesta en español:
    """

    prompt = PromptTemplate(
        template=template,
        input_variables=["context", "question"]
    )

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        chain_type="stuff",
        return_source_documents=True,
        chain_type_kwargs={"prompt": prompt}
    )

    return qa_chain, llm


qa_chain, llm = crear_rag()


def traducir_pregunta_a_ingles(pregunta):
    prompt = f"""
    Traduce la siguiente pregunta médica al inglés académico.
    Mantén términos médicos correctos.

    Reglas:
    - "rinitis alérgica" debe traducirse como "allergic rhinitis".
    - "inmunoterapia" debe traducirse como "immunotherapy".
    - "síntomas" debe traducirse como "symptoms".
    - "tratamiento" debe traducirse como "treatment".
    - Devuelve únicamente la traducción, sin explicaciones.

    Pregunta:
    {pregunta}

    Traducción:
    """

    respuesta = llm.invoke(prompt)
    return respuesta.content.strip()


def responder(pregunta):
    if not pregunta or pregunta.strip() == "":
        return "Por favor escribe una pregunta."

    pregunta_en_ingles = traducir_pregunta_a_ingles(pregunta)

    resultado = qa_chain.invoke({
        "query": pregunta_en_ingles
    })

    respuesta = resultado["result"]
    fuentes = resultado["source_documents"]

    texto_fuentes = "\n\n---\n\n### Fuentes utilizadas\n"

    for i, doc in enumerate(fuentes, start=1):
        fuente = os.path.basename(doc.metadata.get("source", "desconocido"))
        pagina = doc.metadata.get("page", "N/A")
        texto_fuentes += f"{i}. **{fuente}** - página {pagina}\n"

    texto_busqueda = f"\n\n---\n\n**Pregunta usada para búsqueda:** {pregunta_en_ingles}"

    return respuesta + texto_fuentes + texto_busqueda


custom_css = """
body {
    background: #0f172a;
}

.gradio-container {
    max-width: 1150px !important;
    margin: auto !important;
    font-family: 'Inter', sans-serif;
    color: white;
}

#titulo {
    text-align: center;
    background: linear-gradient(90deg, #0f4c81, #1b9aaa);
    color: white;
    padding: 28px;
    border-radius: 20px;
    margin-bottom: 20px;
    box-shadow: 0 4px 20px rgba(0,0,0,0.3);
}

#titulo h1 {
    margin-bottom: 5px;
    font-size: 42px;
}

#titulo h3 {
    margin-top: 0;
    font-weight: 400;
}

#subtitulo {
    text-align: center;
    color: #cbd5e1;
    font-size: 16px;
    margin-bottom: 25px;
}

textarea {
    background: #1e293b !important;
    color: white !important;
    border-radius: 14px !important;
    border: 1px solid #334155 !important;
}

textarea::placeholder {
    color: #94a3b8 !important;
}

button.primary {
    background: linear-gradient(90deg, #0f4c81, #1b9aaa) !important;
    border: none !important;
    color: white !important;
    border-radius: 14px !important;
    font-weight: bold !important;
}

button.primary:hover {
    opacity: 0.92;
}

.boton-pregunta button {
    border-radius: 12px !important;
    background: #1e293b !important;
    color: #e2e8f0 !important;
    border: 1px solid #334155 !important;
}

.boton-pregunta button:hover {
    background: #1b9aaa !important;
    color: white !important;
}

.prose {
    background: #111827 !important;
    padding: 20px !important;
    border-radius: 18px !important;
    border: 1px solid #334155 !important;
    color: #f8fafc !important;
    font-size: 16px !important;
    line-height: 1.7 !important;
}

footer {
    visibility: hidden;
}

.respuesta-box {
    min-height: 500px;
}

"""


with gr.Blocks(css=custom_css, title="AlergoRAG - Rinitis Alérgica") as demo:

    gr.HTML("""
    <div id="titulo">
        <h1>AlergoRAG</h1>
        <h3>Asistente de estudio sobre Rinitis Alérgica</h3>
    </div>

    <p id="subtitulo">
        Sistema RAG para residentes de Alergia e Inmunología Clínica.
        Responde en español usando documentos médicos como fuente.
    </p>
    """)

    with gr.Row():
        with gr.Column(scale=2):
            pregunta = gr.Textbox(
                label="Escribe tu pregunta",
                placeholder="Ejemplo: ¿Qué es la rinitis alérgica?",
                lines=4
            )

            boton = gr.Button("Consultar", variant="primary")

            gr.Markdown("### Preguntas rápidas")

            with gr.Row():
                btn1 = gr.Button("¿Qué es la rinitis alérgica?", elem_classes="boton-pregunta")
                btn2 = gr.Button("Síntomas principales", elem_classes="boton-pregunta")

            with gr.Row():
                btn3 = gr.Button("Clasificación ARIA", elem_classes="boton-pregunta")
                btn4 = gr.Button("Tratamiento", elem_classes="boton-pregunta")

            with gr.Row():
                btn5 = gr.Button("Diagnóstico diferencial", elem_classes="boton-pregunta")
                btn6 = gr.Button("Inmunoterapia", elem_classes="boton-pregunta")

        with gr.Column(scale=3):
            respuesta = gr.Markdown(
                value="Aquí aparecerá la respuesta...",
                elem_classes="respuesta-box"
            )

    boton.click(
        fn=responder,
        inputs=pregunta,
        outputs=respuesta
    )

    btn1.click(lambda: "¿Qué es la rinitis alérgica?", outputs=pregunta)
    btn2.click(lambda: "¿Cuáles son los síntomas principales de la rinitis alérgica?", outputs=pregunta)
    btn3.click(lambda: "¿Cómo se clasifica la rinitis alérgica según ARIA?", outputs=pregunta)
    btn4.click(lambda: "¿Cuál es el tratamiento recomendado para la rinitis alérgica?", outputs=pregunta)
    btn5.click(lambda: "¿Cuáles son los diagnósticos diferenciales de la rinitis alérgica?", outputs=pregunta)
    btn6.click(lambda: "¿Qué papel tiene la inmunoterapia en la rinitis alérgica?", outputs=pregunta)

    gr.Markdown("""
    ---
    **Aviso:** Esta herramienta tiene fines educativos y no sustituye el juicio clínico ni las guías oficiales.
    """)


if __name__ == "__main__":
    demo.launch()