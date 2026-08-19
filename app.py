"""
DocuBot - AI Document Q&A Chatbot
A Retrieval-Augmented Generation (RAG) chatbot that lets users upload a PDF
and ask natural-language questions about its content.

Author: Pasumarthi Tejasri
Tech stack: Python, LangChain, HuggingFace Embeddings, ChromaDB, Streamlit
"""

import os
import tempfile

import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from langchain_community.llms import HuggingFaceHub


# ---------------------------------------------------------------------------
# Pipeline helpers
# ---------------------------------------------------------------------------

def load_and_split_pdf(pdf_path: str, chunk_size: int = 1000, chunk_overlap: int = 150):
    """Load a PDF and split it into overlapping text chunks for embedding."""
    loader = PyPDFLoader(pdf_path)
    pages = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_documents(pages)
    return chunks


def build_vectorstore(chunks, persist_directory: str = "vectorstore"):
    """Embed document chunks and store them in a local Chroma vector store."""
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_directory,
    )
    return vectordb


def build_qa_chain(vectordb, hf_token: str):
    """Wire up a retriever + LLM into a RetrievalQA chain."""
    llm = HuggingFaceHub(
        repo_id="google/flan-t5-large",
        huggingfacehub_api_token=hf_token,
        model_kwargs={"temperature": 0.2, "max_length": 512},
    )
    retriever = vectordb.as_retriever(search_kwargs={"k": 4})
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
    )
    return qa_chain


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------

def main():
    st.set_page_config(page_title="DocuBot", page_icon="📄")
    st.title("📄 DocuBot — Ask questions about your PDF")
    st.caption("Upload a PDF, then ask questions grounded in its content (RAG).")

    hf_token = st.sidebar.text_input("HuggingFace API token", type="password")
    uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])

    if "qa_chain" not in st.session_state:
        st.session_state.qa_chain = None

    if uploaded_file and hf_token and st.button("Process document"):
        with st.spinner("Reading and indexing document..."):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded_file.read())
                tmp_path = tmp.name

            chunks = load_and_split_pdf(tmp_path)
            vectordb = build_vectorstore(chunks)
            st.session_state.qa_chain = build_qa_chain(vectordb, hf_token)
            os.unlink(tmp_path)
        st.success(f"Document indexed into {len(chunks)} chunks. Ask away!")

    if st.session_state.qa_chain:
        question = st.text_input("Your question")
        if question:
            with st.spinner("Thinking..."):
                result = st.session_state.qa_chain({"query": question})
            st.markdown("### Answer")
            st.write(result["result"])

            with st.expander("Source passages used"):
                for i, doc in enumerate(result["source_documents"], 1):
                    st.markdown(f"**Source {i} (page {doc.metadata.get('page', '?')})**")
                    st.write(doc.page_content[:500] + "...")
    else:
        st.info("Upload a PDF and enter your HuggingFace API token to get started.")


if __name__ == "__main__":
    main()
