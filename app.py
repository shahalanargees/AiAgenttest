import os
import streamlit as st

from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter

from transformers import pipeline
from langchain_community.llms import HuggingFacePipeline


# -------------------------
# PAGE
# -------------------------

st.set_page_config(
    page_title="PDF AI Agent",
    page_icon="📄"
)

st.title("📄 PDF AI Agent")


# -------------------------
# SESSION STATE
# -------------------------

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

if "messages" not in st.session_state:
    st.session_state.messages = []


# -------------------------
# MODEL
# -------------------------

@st.cache_resource
def load_llm():
    pipe = pipeline(
        "text2text-generation",
        model="google/flan-t5-small",
        max_new_tokens=256
    )

    return HuggingFacePipeline(
        pipeline=pipe
    )


@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


# -------------------------
# SIDEBAR
# -------------------------

with st.sidebar:

    st.header("Upload PDFs")

    uploaded_files = st.file_uploader(
        "Choose PDF files",
        type="pdf",
        accept_multiple_files=True
    )

    process_btn = st.button("Process PDFs")


# -------------------------
# PROCESS PDFs
# -------------------------

if process_btn and uploaded_files:

    try:

        os.makedirs("uploads", exist_ok=True)

        all_docs = []

        for file in uploaded_files:

            pdf_path = os.path.join(
                "uploads",
                file.name
            )

            with open(pdf_path, "wb") as f:
                f.write(file.getbuffer())

            loader = PyPDFLoader(pdf_path)

            docs = loader.load()

            all_docs.extend(docs)

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )

        chunks = splitter.split_documents(all_docs)

        embeddings = load_embeddings()

        vectorstore = FAISS.from_documents(
            chunks,
            embeddings
        )

        st.session_state.vectorstore = vectorstore

        st.success("PDFs processed successfully")

    except Exception as e:
        st.error(f"Error: {e}")


# -------------------------
# DISPLAY CHAT
# -------------------------

for msg in st.session_state.messages:

    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])


# -------------------------
# CHAT INPUT
# -------------------------

question = st.chat_input(
    "Ask a question about your PDFs..."
)

if question:

    st.session_state.messages.append(
        {
            "role": "user",
            "content": question
        }
    )

    with st.chat_message("user"):
        st.markdown(question)

    if st.session_state.vectorstore is None:

        answer = "Please upload and process PDFs first."

    else:

        try:

            retriever = (
                st.session_state.vectorstore
                .as_retriever(search_kwargs={"k": 5})
            )

            docs = retriever.invoke(question)

            context = ""

            for doc in docs:
                context += doc.page_content + "\n\n"

            llm = load_llm()

            prompt = f"""
Answer only from the context below.

If the answer is not found, say so:


Context:
{context}

Question:
{question}
"""

            answer = llm.invoke(prompt)

        except Exception as e:

            answer = f"Error: {e}"

    with st.chat_message("assistant"):
        st.markdown(answer)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer
        }
    )