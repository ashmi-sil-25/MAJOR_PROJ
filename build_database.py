import os
import logging
from tqdm import tqdm

# Import your custom modules
from config import settings 
from parsers import parse_document
from preprocess import chunk_document
from qa_engine import QAEngine
from faiss_helper import FAISSHelper
from sqlite_store import FAISSMetadataStore

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def main():
    """
    The main pipeline to build the knowledge base.
    1. Clear old data.
    2. Initialize AI models.
    3. Parse and chunk all documents.
    4. Create vector embeddings.
    5. Store vectors in FAISS and metadata in SQLite.
    """
    logger.info("🚀 Starting new knowledge base build...")
    
    # Get settings from the imported settings variable
    index_name = settings.INDEX_NAME
    data_dir = "data"

    # --- 1. Clear old data ---
    logger.info(f"Clearing any old data for index: {index_name}")
    FAISSHelper.delete_index(index_name)
    
    # --- 2. Initialize AI models ---
    qa_engine = QAEngine()
    
    # --- 3. Parse and Chunk all documents ---
    all_chunks = []
    doc_paths = [os.path.join(data_dir, f) for f in os.listdir(data_dir) if not f.startswith('.')]

    for doc_path in doc_paths:
        try:
            logger.info(f"Parsing document: {os.path.basename(doc_path)}")
            parsed_doc = parse_document(doc_path)
            
            logger.info(f"Chunking document: {os.path.basename(doc_path)}")
            
            # --- THIS IS THE "GOLDILOCKS" SETTING ---
            # This chunk size is the sweet spot:
            # Not too big (which confuses the AI)
            # Not too small (which splits answers in half)
            chunks = chunk_document(
                parsed_doc, 
                chunk_size=120,  # The "just right" chunk size
                overlap=30       # A good overlap
            )
            all_chunks.extend(chunks)
        except Exception as e:
            logger.error(f"Failed to process {doc_path}: {e}")

    if not all_chunks:
        logger.warning("No chunks were generated. Exiting build process.")
        return

    # --- 4. Create vector embeddings ---
    logger.info(f"Creating embeddings for {len(all_chunks)} chunks...")
    texts = [chunk['text'] for chunk in all_chunks]
    embeddings = qa_engine.get_embeddings(texts)
    
    # --- 5. Store in databases ---
    logger.info("Storing vectors and metadata in the databases...")
    metadata_list = [{"text": chunk['text'], "source": chunk['source_file'], "page": chunk['page_num']} for chunk in all_chunks]
    
    FAISSHelper.store_vectors(
        index_name=index_name,
        embeddings=embeddings,
        metadata=metadata_list
    )
    
    logger.info("✨ Knowledge base build complete!")

if __name__ == "__main__":
    main()

    

