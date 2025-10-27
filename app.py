import os
import logging
import streamlit as st
import base64
from config import settings
from qa_engine import QAEngine
from faiss_helper import FAISSHelper
from sqlite_store import FAISSMetadataStore

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# --- Caching ---
@st.cache_resource
def load_qa_engine():
    """Loads the QAEngine with its models into the Streamlit cache."""
    logger.info("--- Loading AI Models (this happens only once) ---")
    engine = QAEngine()
    logger.info("--- AI Models Loaded ---")
    return engine

@st.cache_data
def get_base64_of_pdf(file_path: str) -> str:
    """Reads a PDF file and returns its Base64 encoded string."""
    try:
        with open(file_path, "rb") as f:
            data = f.read()
        return base64.b64encode(data).decode('utf-8')
    except FileNotFoundError:
        logger.error(f"PDF file not found at {file_path}")
        return None
    except Exception as e:
        logger.error(f"Error reading PDF {file_path}: {e}")
        return None

# --- Page Configuration ---
st.set_page_config(
    page_title="Document QA System",
    page_icon="📄",
    layout="wide"
)

# --- Check if "Brain" Exists ---
if not os.path.exists(settings.DB_PATH) or not os.path.exists(settings.FAISS_INDEX_PATH):
    st.error("❌ Knowledge base not found! Please run `python build_database.py` first.")
    st.stop()

# --- Load Models ---
try:
    qa_engine = load_qa_engine()
except Exception as e:
    st.error(f"Failed to load AI models. Error: {e}")
    st.stop()

# --- App Title ---
st.title("📄 Document Q&A System")
st.info("Ask a question about your documents. Sources will appear below the answer.")

# --- Initialize Session State ---
if "messages" not in st.session_state:
    st.session_state.messages = []
if "selected_source_path" not in st.session_state:
    st.session_state.selected_source_path = None
if "selected_source_page" not in st.session_state:
    st.session_state.selected_source_page = 1

# --- Two-Column Layout ---
col1, col2 = st.columns([1, 1])

# --- Column 1: Chat Interface ---
with col1:
    st.header("Chat")

    # Display past chat messages
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and "sources" in msg:
                # Keep sources collapsed in history
                with st.expander("Show Sources"):
                    for i, src in enumerate(msg["sources"], 1):
                        src_path = src['source']
                        src_page = src['page']
                        src_snippet = src['snippet']
                        
                        st.markdown(f"**Source {i}:** {os.path.basename(src_path)} (Page {src_page})")
                        st.info(f"Snippet: \"{src_snippet[:150]}...\"")
                        
                        button_key = f"{msg['id']}_src_{i}"
                        if st.button(f"View Source {i} in Viewer", key=button_key):
                            st.session_state.selected_source_path = src_path
                            st.session_state.selected_source_page = src_page
                            st.rerun()
                        st.divider()

    # Handle new chat input
    if query := st.chat_input("Ask your question here..."):
        # --- NEW: Clear the PDF viewer when a new question is asked ---
        st.session_state.selected_source_path = None
        st.session_state.selected_source_page = 1
        # --- END NEW ---

        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)

        # Process the query and get the answer
        with st.chat_message("assistant"):
            with st.spinner("Searching documents and finding the best answer..."):
                try:
                    # 1. Create Embedding
                    query_embedding = qa_engine.get_embeddings([query])[0]

                    # 2. Search for Chunks (Get 10 clues)
                    retrieved_chunks = FAISSHelper.query_vector(
                        index_name=settings.INDEX_NAME,
                        query_embedding=query_embedding,
                        top_k=10  
                    )

                    if not retrieved_chunks:
                        st.warning("No relevant chunks were found.")
                        best_answer, best_score, sources_for_display = "Sorry, I couldn't find any relevant information.", 0, []
                    else:
                        # 3. Find Answer in Chunks (the "Precise" way)
                        best_answer = "Could not find a specific answer."
                        best_score = 0.0
                        sources_for_display = []

                        for i, chunk in enumerate(retrieved_chunks):
                            metadata = chunk.get('metadata', {})
                            context = metadata.get('text', '')
                            
                            answer = qa_engine.find_answer(query, context)
                            if answer['score'] > best_score:
                                best_score = answer['score']
                                best_answer = answer['answer']

                            if i < 3:
                                sources_for_display.append({
                                    "source": metadata.get('source', 'N/A'), 
                                    "page": metadata.get('page', 'N/A'), 
                                    "snippet": context
                                })

                    # 4. Display the results
                    response_content = f"**{best_answer}**"
                    st.markdown(response_content)

                    # 5. Display sources as buttons
                    # --- NEW: Sources are now collapsed by default ---
                    with st.expander("📚 Show Sources", expanded=False): 
                    # --- END NEW ---
                        if not sources_for_display:
                            st.write("No sources were found for this answer.")
                        else:
                            for i, src in enumerate(sources_for_display, 1):
                                src_path = src['source']
                                src_page = src['page']
                                src_snippet = src['snippet']
                                
                                st.markdown(f"**Source {i}:** {os.path.basename(src_path)} (Page {src_page})")
                                st.info(f"Snippet: \"{src_snippet[:150]}...\"")
                                
                                button_key = f"{len(st.session_state.messages)}_src_{i}"
                                if st.button(f"View Source {i} in Viewer", key=button_key):
                                    st.session_state.selected_source_path = src_path
                                    st.session_state.selected_source_page = src_page
                                    st.rerun()
                                st.divider()

                    # Add the full response to session state
                    st.session_state.messages.append({
                        "role": "assistant", 
                        "content": response_content, 
                        "sources": sources_for_display,
                        "id": len(st.session_state.messages) 
                    })

                except Exception as e:
                    logger.error(f"An error occurred during query processing: {e}")
                    st.error(f"An error occurred: {e}")
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": f"Sorry, an error occurred: {e}"
                    })

# --- Column 2: PDF Viewer ---
with col2:
    st.header("Document Viewer")
    
    if st.session_state.selected_source_path is None:
        st.info("Click a 'View Source' button in the chat to display the document here.")
    else:
        file_path = st.session_state.selected_source_path
        page_num = st.session_state.selected_source_page

        if not os.path.exists(file_path):
            st.error(f"File not found: {file_path}")
        else:
            pdf_base64 = get_base64_of_pdf(file_path)
            if pdf_base64:
                pdf_display = f'data:application/pdf;base64,{pdf_base64}#page={page_num}'
                st.markdown(f'<iframe src="{pdf_display}" width="100%" height="800px" style="border: none;"></iframe>', unsafe_allow_html=True)
            else:
                st.error("Could not load the PDF file.")

