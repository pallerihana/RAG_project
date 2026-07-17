import os
import streamlit as st
from utils.helpers import logger, validate_api_key, clean_directory
from utils.document_loader import DocumentLoader
from utils.text_splitter import DocumentSplitter
from utils.embeddings import EmbeddingManager
from utils.vector_store import VectorStoreManager
from utils.rag_chain import RAGChainManager

# Define directories using absolute paths relative to the script's location
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "data")
VECTOR_DB_DIR = os.path.join(SCRIPT_DIR, "vector_db")

# Create directories if they do not exist
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(VECTOR_DB_DIR, exist_ok=True)

# Page Configuration
st.set_page_config(
    page_title="Smart RAG Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for rich aesthetics and dark mode responsiveness
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Outfit:wght@300;400;500;600;700;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    h1, h2, h3, h4, h5, h6 {
        font-family: 'Outfit', sans-serif;
        font-weight: 700;
    }
    
    /* Citations custom card design */
    .source-container {
        margin-top: 10px;
        padding: 14px;
        border-radius: 10px;
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.08);
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
        transition: all 0.2s ease-in-out;
    }
    
    .source-container:hover {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(79, 70, 229, 0.3);
    }
    
    .source-title {
        font-weight: 600;
        font-size: 0.88rem;
        color: #818CF8;
        margin-bottom: 5px;
    }
    
    .source-text {
        font-size: 0.85rem;
        color: #94A3B8;
        line-height: 1.5;
        font-style: italic;
    }
</style>
""", unsafe_allow_html=True)

# Initialize Session State variables
if "messages" not in st.session_state:
    st.session_state.messages = []
if "processed" not in st.session_state:
    st.session_state.processed = False
if "uploaded_files_cache" not in st.session_state:
    st.session_state.uploaded_files_cache = []

# Instantiate VectorStoreManager
vector_mgr = VectorStoreManager(persist_directory=VECTOR_DB_DIR)

# Sidebar UI
with st.sidebar:
    st.title("Smart RAG Assistant")
    st.write("An intelligent RAG assistant grounded in your custom document knowledge base.")
    st.markdown("---")

    # API Key Config (checks env variable first, fallback to user entry)
    st.subheader("🔑 API Configuration")
    env_api_key = os.environ.get("GEMINI_API_KEY", "")
    api_key = st.text_input(
        "Google Gemini API Key",
        type="password",
        value=env_api_key,
        help="Input your Gemini API key. This key is used securely in-session only."
    )

    # Document Uploader
    st.subheader("📁 Upload Documents")
    uploaded_files = st.file_uploader(
        "Select documents to query:",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
        help="Supports PDF, DOCX, and TXT files. You can choose multiple files."
    )

    # Process and Clear buttons
    col1, col2 = st.columns(2)
    with col1:
        process_button = st.button("Process Docs", use_container_width=True, type="primary")
    with col2:
        clear_button = st.button("Clear DB", use_container_width=True, type="secondary")

    # Clear DB Logic
    if clear_button:
        try:
            with st.spinner("Wiping database..."):
                vector_mgr.clear_database()
                clean_directory(DATA_DIR)
                st.session_state.messages = []
                st.session_state.processed = False
                st.session_state.uploaded_files_cache = []
            st.success("Database and history cleared!")
            st.rerun()
        except Exception as e:
            st.error(f"Failed to clear database: {str(e)}")

    # Process Docs Logic
    if process_button:
        if not api_key:
            st.error("Please enter a Google Gemini API Key first.")
        elif not uploaded_files:
            st.error("Please upload at least one document.")
        else:
            try:
                # Set environment variables explicitly to prevent LangChain fallback conflicts
                os.environ["GOOGLE_API_KEY"] = api_key.strip()
                os.environ["GEMINI_API_KEY"] = api_key.strip()

                # Validate API key
                with st.spinner("Validating API Key..."):
                    valid_key = validate_api_key(api_key)
                
                if not valid_key:
                    st.error("Invalid Gemini API Key. Please verify your key and try again.")
                else:
                    # Clean the raw data folder first
                    clean_directory(DATA_DIR)
                    
                    # 1. Save uploaded files to the data folder
                    saved_paths = []
                    for uploaded_file in uploaded_files:
                        file_path = os.path.join(DATA_DIR, uploaded_file.name)
                        with open(file_path, "wb") as f:
                            f.write(uploaded_file.getbuffer())
                        saved_paths.append(file_path)

                    # Initialise progressive visual indicator
                    progress_bar = st.progress(0, text="Initializing processing...")
                    
                    # Step 2: Extracting Text
                    progress_bar.progress(15, text="Extracting Text...")
                    documents = DocumentLoader.load_multiple_files(saved_paths)
                    
                    if not documents:
                        raise ValueError("No extractable text found in uploaded documents.")

                    # Step 3: Chunking Documents
                    progress_bar.progress(45, text="Chunking Documents...")
                    splitter = DocumentSplitter()
                    chunks = splitter.split_documents(documents)
                    
                    # Step 4: Creating Embeddings
                    progress_bar.progress(70, text="Creating Embeddings...")
                    embeddings = EmbeddingManager.get_embeddings(api_key)
                    
                    # Step 5: Storing in Vector Database
                    progress_bar.progress(90, text="Storing in Vector Database...")
                    vector_mgr.add_documents(chunks, embeddings)
                    
                    progress_bar.progress(100, text="Ready!")
                    
                    st.session_state.processed = True
                    st.session_state.uploaded_files_cache = [f.name for f in uploaded_files]
                    st.toast("Documents processed and indexed successfully!")
                    
                    # Delete the progress bar after successful run
                    progress_bar.empty()
                    st.rerun()
            except Exception as e:
                st.error(f"Processing failed: {str(e)}")

# Main Interface UI
st.title("Document Chat Assistant")
st.write("Ask questions about your uploaded documents.")

# Show notification panel for indexed files
if st.session_state.uploaded_files_cache:
    st.info(f"📚 **Indexed Knowledge Base:** {', '.join(st.session_state.uploaded_files_cache)}")
else:
    st.warning("⚠️ No documents indexed yet. Upload files and click **Process Docs** in the sidebar to start.")

# Display Chat History
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        # Render references if assistant response contains them
        if message["role"] == "assistant" and message.get("sources"):
            with st.expander("📚 View Sources & Citations", expanded=False):
                for idx, src in enumerate(message["sources"]):
                    st.markdown(f"""
                    <div class="source-container">
                        <div class="source-title">[{idx+1}] Source: {src['source']}</div>
                        <div class="source-text">"{src['content']}"</div>
                    </div>
                    """, unsafe_allow_html=True)

# Chat Input Handler
if prompt := st.chat_input("Ask a question about your documents..."):
    # Render user prompt
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Validations before query execution
    if not api_key:
        st.error("Please configure your Google Gemini API Key in the sidebar.")
    elif not st.session_state.processed:
        st.warning("Please upload and index documents before chatting.")
    else:
        with st.chat_message("assistant"):
            try:
                # Set environment variables explicitly to prevent LangChain fallback conflicts
                os.environ["GOOGLE_API_KEY"] = api_key.strip()
                os.environ["GEMINI_API_KEY"] = api_key.strip()

                # Query progress indicator
                progress_bar = st.progress(0, text="Connecting to database...")

                # 1. Load Embeddings Model
                embeddings = EmbeddingManager.get_embeddings(api_key)
                
                # 2. Retrieve Relevant Chunks
                progress_bar.progress(30, text="Searching documents for answers...")
                retrieved_chunks = vector_mgr.retrieve_relevant_chunks(prompt, embeddings, k=5)
                
                # 3. Invoke LLM Generation
                progress_bar.progress(70, text="Synthesizing response with Gemini 2.5 Flash...")
                chain_mgr = RAGChainManager(api_key)
                result = chain_mgr.generate_answer(prompt, retrieved_chunks)
                
                progress_bar.progress(100, text="Done!")
                
                answer = result["answer"]
                sources = result["sources"]
                
                # Display output
                st.markdown(answer)
                
                if sources:
                    with st.expander("📚 View Sources & Citations", expanded=False):
                        for idx, src in enumerate(sources):
                            st.markdown(f"""
                            <div class="source-container">
                                <div class="source-title">[{idx+1}] Source: {src['source']}</div>
                                <div class="source-text">"{src['content']}"</div>
                            </div>
                            """, unsafe_allow_html=True)
                
                # Save assistant response to state
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })
                
                # Remove progress bar
                progress_bar.empty()
            except Exception as e:
                st.error(f"An error occurred while answering your question: {str(e)}")
                logger.error(f"Query execution failed: {str(e)}")
