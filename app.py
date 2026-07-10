import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import Ollama
from langchain_classic.chains import RetrievalQA

# --------------------------------------------------
# PAGE TITLE
# --------------------------------------------------

st.set_page_config(
    page_title="RAG Chatbot For Domain Knowledge",
    page_icon="📚"
)

st.title("📚 RAG Chatbot For Domain Knowledge")

# --------------------------------------------------
# SESSION MEMORY
# --------------------------------------------------

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "confidence" not in st.session_state:
    st.session_state.confidence = 0

if "source_docs" not in st.session_state:
    st.session_state.source_docs = []

# --------------------------------------------------
# FILE UPLOADER
# --------------------------------------------------

uploaded_file = st.file_uploader(
    "Upload a PDF",
    type="pdf"
)

# --------------------------------------------------
# MAIN APPLICATION
# --------------------------------------------------

if uploaded_file:

    # ----------------------------------------------
    # SAVE PDF FILE
    # ----------------------------------------------

    with open("temp.pdf", "wb") as f:
        f.write(uploaded_file.read())

    # ----------------------------------------------
    # LOAD PDF
    # ----------------------------------------------

    loader = PyPDFLoader("temp.pdf")

    documents = loader.load()

    # ----------------------------------------------
    # SPLIT TEXT
    # REDUCED MEMORY USAGE
    # ----------------------------------------------

    text_splitter = CharacterTextSplitter(
        chunk_size=200,
        chunk_overlap=10
    )

    docs = text_splitter.split_documents(documents)

    # ----------------------------------------------
    # EMBEDDINGS
    # ----------------------------------------------

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # ----------------------------------------------
    # VECTOR DATABASE
    # ----------------------------------------------

    vectorstore = FAISS.from_documents(
        docs,
        embeddings
    )

    # ----------------------------------------------
    # LLM MODEL
    # ----------------------------------------------

    llm = Ollama(
        model="phi3:mini",
        num_thread=2,
        temperature=0.3
    )

    # ----------------------------------------------
    # QA CHAIN
    # ----------------------------------------------

    qa = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=vectorstore.as_retriever(
            search_kwargs={"k": 1}
        ),
        return_source_documents=True
    )

    # ----------------------------------------------
    # USER INPUT
    # ----------------------------------------------

    query = st.text_input(
        "Ask a question from the PDF"
    )

    # ----------------------------------------------
    # PROCESS QUERY
    # ----------------------------------------------

    if query:

        # ------------------------------------------
        # MEMORY CONTEXT
        # ------------------------------------------

        history_context = ""

        # ONLY LAST MESSAGE
        for q, a in st.session_state.chat_history[-1:]:

            history_context += f"User: {q}\n"

            history_context += f"Bot: {a}\n"

        final_query = history_context + "User: " + query

        # ------------------------------------------
        # RUN QA WITH ERROR HANDLING
        # ------------------------------------------

        try:

            with st.spinner("Generating Answer..."):

                result = qa(
                    {"query": final_query}
                )

            answer = result["result"]

            source_docs = result["source_documents"]

        except Exception as e:

            st.error(
                "⚠️ Memory Limit Reached!"
            )

            st.write(
                "Try shorter questions or restart the app."
            )

            st.stop()

        # ------------------------------------------
        # CONFIDENCE SCORE
        # ------------------------------------------

        docs_scores = vectorstore.similarity_search_with_score(
            query,
            k=1
        )

        scores = [
            score for _, score in docs_scores
        ]

        avg_score = sum(scores) / len(scores)

        confidence = max(
            0,
            min(
                1,
                1 - (avg_score / 10)
            )
        )

        # ------------------------------------------
        # STORE VALUES
        # ------------------------------------------

        st.session_state.confidence = confidence

        st.session_state.source_docs = source_docs

        st.session_state.chat_history.append(
            (query, answer)
        )

    # --------------------------------------------------
    # CHAT DISPLAY
    # --------------------------------------------------

    for q, a in st.session_state.chat_history:

        # USER MESSAGE

        st.markdown(
            f"""
            <div style='
            background:#DCF8C6;
            padding:10px;
            border-radius:10px;
            margin:5px'>
            <b>You:</b> {q}
            </div>
            """,
            unsafe_allow_html=True
        )

        # BOT MESSAGE

        st.markdown(
            f"""
            <div style='
            background:#F1F0F0;
            padding:10px;
            border-radius:10px;
            margin:5px'>
            <b>Bot:</b> {a}
            </div>
            """,
            unsafe_allow_html=True
        )

    # --------------------------------------------------
    # SHOW CONFIDENCE SCORE
    # --------------------------------------------------

    if st.session_state.chat_history:

        st.write("### 🔍 Confidence Score")

        st.write(
            f"{round(st.session_state.confidence * 100, 2)}%"
        )

    # --------------------------------------------------
    # SOURCE DOCUMENTS
    # --------------------------------------------------

    if st.session_state.chat_history:

        st.write("### 📄 Source Citations")

        for i, doc in enumerate(
            st.session_state.source_docs
        ):

            st.write(f"**Source {i+1}:**")

            st.write(
                doc.page_content[:300] + "..."
            )

    # --------------------------------------------------
    # RECENT MEMORY
    # --------------------------------------------------

    st.write("### 🧠 Recent Context")

    for q, a in st.session_state.chat_history[-1:]:

        st.write(f"**You:** {q}")

        st.write(f"**Bot:** {a}")

    # --------------------------------------------------
    # CLEAR CHAT BUTTON
    # --------------------------------------------------

    if st.button("🗑️ Clear Memory"):

        st.session_state.chat_history = []

        st.session_state.confidence = 0

        st.session_state.source_docs = []

        st.success("Memory Cleared Successfully")
