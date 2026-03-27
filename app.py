import streamlit as st
from langchain_community.document_loaders import DirectoryLoader, TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from dotenv import load_dotenv
import re, unicodedata, os

load_dotenv()

# ── PAGE SETUP ──────────────────────────────────────────────
st.set_page_config(page_title="RAG Chatbot", page_icon="🤖")
st.title("🤖 My RAG Chatbot")
st.caption("Apne documents se question poochho!")

# ── LOAD EVERYTHING (sirf ek baar) ─────────────────────────
@st.cache_resource
def setup():
    # Load
    tx_loader = DirectoryLoader(
        "D:\\vk--sp RAG\\project1\\doument",
        glob="**/*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"}
    )
    pdf_loader = DirectoryLoader(
        "D:\\vk--sp RAG\\project1\\doument",
        glob="**/*.pdf",
        loader_cls=PyPDFLoader
    )
    data = tx_loader.load() + pdf_loader.load()

    # Split
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    chunks = splitter.split_documents(data)

    # Clean
    for doc in chunks:
        text = unicodedata.normalize("NFKD", doc.page_content)
        doc.page_content = re.sub(r'[^\x00-\x7F]+', ' ', text)
    chunks = [doc for doc in chunks if doc.page_content.strip()]

    # Embed
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    vectorstore = FAISS.from_documents(chunks, embeddings)

    # LLM
    llm = ChatGroq(
        api_key=os.getenv("GROQ_API_KEY"),
        model_name="llama-3.3-70b-versatile",
        temperature=0.2
    )

    # Chain
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    prompt = ChatPromptTemplate.from_template("""
    Answer the question based on the context below.
    Context: {context}
    Question: {question}
    Answer:""")

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain

# ── CHAT HISTORY ────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []

# Purani messages dikhao
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# ── LOADING ─────────────────────────────────────────────────
with st.spinner("Documents load ho rahe hain... ⏳"):
    chain = setup()

# ── INPUT ───────────────────────────────────────────────────
question = st.chat_input("Kuch bhi poochho...")

if question:
    # User message dikhao
    with st.chat_message("user"):
        st.write(question)
    st.session_state.messages.append({"role": "user", "content": question})

    # Answer lo
    with st.chat_message("assistant"):
        with st.spinner("Soch raha hoon... 🤔"):
            answer = chain.invoke(question)
        st.write(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer})