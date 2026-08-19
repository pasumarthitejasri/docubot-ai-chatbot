# DocuBot — AI Document Q&A Chatbot

A Retrieval-Augmented Generation (RAG) chatbot that lets you upload a PDF and
ask natural-language questions about it, with answers grounded in the
document's actual content rather than the model's general knowledge.

## How it works

1. **Load & split** — the PDF is loaded page by page and split into
   overlapping ~1000-character chunks (`RecursiveCharacterTextSplitter`) so
   that context isn't cut off mid-thought.
2. **Embed & store** — each chunk is converted into a vector embedding using
   a HuggingFace sentence-transformer model and stored in a local **ChromaDB**
   vector database.
3. **Retrieve & answer** — when you ask a question, the most relevant chunks
   are retrieved by similarity search and passed to an LLM along with your
   question, so the answer is grounded in the retrieved text instead of the
   model just guessing.

## Tech stack

- **Python**
- **LangChain** — document loading, text splitting, RetrievalQA chain
- **HuggingFace** — sentence-transformer embeddings + hosted LLM inference
- **ChromaDB** — local vector store for semantic search
- **Streamlit** — interactive web UI

## Running it locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

You'll need a free HuggingFace API token (from huggingface.co/settings/tokens)
to run the LLM inference call — enter it in the sidebar when the app opens.

## Project structure

```
docubot-ai-chatbot/
├── app.py              # Streamlit app + RAG pipeline
├── requirements.txt
└── README.md
```

## Example usage

1. Upload a PDF (e.g. a research paper, syllabus, or report)
2. Click "Process document" — this chunks and embeds the file
3. Ask a question in plain English
4. DocuBot returns an answer plus the exact source passages it used
