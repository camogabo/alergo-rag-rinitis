---
title: AlergoRAG Rinitis
emoji: 🩺
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.14.0
python_version: '3.10'
app_file: app.py
pinned: false
---

# AlergoRAG - Asistente de estudio sobre Rinitis Alérgica

## Descripción del proyecto

AlergoRAG es un sistema RAG (Retrieval-Augmented Generation) desarrollado como proyecto académico para la Maestría en Inteligencia Artificial.

La aplicación funciona como un asistente de estudio para residentes de Alergia e Inmunología Clínica, permitiendo realizar preguntas sobre rinitis alérgica utilizando documentos médicos PDF como fuente de información.

El sistema utiliza embeddings y búsqueda semántica para recuperar fragmentos relevantes de los documentos y posteriormente generar respuestas en español mediante modelos de OpenAI.

Aunque muchos de los documentos fuente están en inglés, el sistema es capaz de:

- traducir automáticamente las preguntas al inglés médico,
- recuperar información relevante,
- y responder en español.

La aplicación incluye:

- Interfaz web interactiva con Gradio
- Sistema RAG con búsqueda semántica
- Base vectorial usando ChromaDB
- Integración con OpenAI API
- Referencias de documentos utilizados en cada respuesta
- Diseño visual orientado a estudiantes de medicina

---

# Tecnologías utilizadas

## Frontend

- Gradio

## Backend / IA

- Python
- LangChain
- OpenAI API
- ChromaDB

## Modelos utilizados

- GPT-4o-mini
- text-embedding-3-small

## Procesamiento de documentos

- PyPDFLoader
- RecursiveCharacterTextSplitter

## Deployment

- Hugging Face Spaces

---

# Arquitectura del sistema

```text
Documentos PDF
       ↓
Carga de documentos
       ↓
Chunking (fragmentación)
       ↓
Embeddings OpenAI
       ↓
Base vectorial ChromaDB
       ↓
Retriever semántico
       ↓
GPT-4o-mini
       ↓
Respuesta en español
```

---

# Estructura del proyecto

```text
alergo-rag-rinitis/
├── app.py
├── requirements.txt
├── README.md
├── screenshots/
│   ├── home.png
│   └── response.png
└── docs/
    ├── archivo1.pdf
    ├── archivo2.pdf
    └── ...
```

---

# Instalación y ejecución local

## 1. Clonar el repositorio

```bash
git clone https://github.com/TU_USUARIO/TU_REPO.git
cd TU_REPO
```

---

## 2. Crear entorno virtual (opcional)

```bash
python -m venv venv
```

Activar entorno:

### Windows

```bash
venv\Scripts\activate
```

### Mac/Linux

```bash
source venv/bin/activate
```

---

## 3. Instalar dependencias

```bash
pip install -r requirements.txt
```

---

## 4. Configurar API Key de OpenAI

Crear una variable de entorno:

### Windows

```bash
set OPENAI_API_KEY=TU_API_KEY
```

### Mac/Linux

```bash
export OPENAI_API_KEY=TU_API_KEY
```

---

## 5. Ejecutar la aplicación

```bash
python app.py
```

La aplicación abrirá una interfaz web local de Gradio.

---

# Link de la aplicación desplegada

## Hugging Face Spaces

https://huggingface.co/spaces/camogabo/RAG_allergic_rhinitis

---

# Capturas de pantalla

## Pantalla principal

![Pantalla principal](screenshots/home.png)

---

## Ejemplo de respuesta del sistema

![Respuesta del sistema](screenshots/response.png)

---

# Ejemplos de preguntas

- ¿Qué es la rinitis alérgica?
- ¿Cuáles son los síntomas principales?
- ¿Cómo se clasifica según ARIA?
- ¿Cuál es el tratamiento recomendado?
- ¿Qué papel tiene la inmunoterapia?
- ¿Cuáles son los diagnósticos diferenciales?

---

# Características principales

- Sistema RAG basado en PDFs médicos
- Traducción automática de preguntas español → inglés médico
- Respuestas generadas en español
- Referencias de documentos utilizados
- Interfaz moderna en dark mode
- Compatible con documentos médicos en inglés

---

# Consideraciones

Esta herramienta tiene fines educativos y no sustituye:

- juicio clínico,
- guías oficiales,
- ni evaluación médica profesional.

---

# Autor

Gabriel Castellanos Morales  
Proyecto académico — Maestría en Inteligencia Artificial