import os
import logging
from config import settings
from qa_engine import QAEngine
from faiss_helper import FAISSHelper
from sqlite_store import FAISSMetadataStore

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def main():
    """
    Loads the pre-built knowledge base and starts the interactive QA session.
    """
    index_name = settings.INDEX_NAME
    
    # Check if the database files exist before starting
    if not os.path.exists(settings.DB_PATH) or not os.path.exists(settings.FAISS_INDEX_PATH):
        logger.error("❌ Knowledge base not found!")
        logger.error(f"DB Path: {settings.DB_PATH}")
        logger.error(f"FAISS Path: {settings.FAISS_INDEX_PATH}")
        logger.error("Please build it first by running: python build_database.py")
        return

    logger.info("🚀 Initializing QA System...")
    qa_engine = QAEngine()
    
    logger.info("✅ QA System is ready. Ask a question or type 'exit' to quit.")
    print("="*50)

    while True:
        try:
            query = input("You: ")
            if query.lower().strip() == 'exit':
                logger.info("👋 Goodbye!")
                break
            if not query.strip():
                continue

            # --- 1. Create Embedding ---
            logger.info(f"Creating embedding for query: {query}")
            query_embedding = qa_engine.get_embeddings([query])[0]

            # --- 2. Search for Chunks ---
            logger.info("Searching for relevant chunks...")
            # We will retrieve 10 chunks to give the "large" reader model
            # the best possible context to find the answer.
            retrieved_chunks = FAISSHelper.query_vector(
                index_name=index_name,
                query_embedding=query_embedding,
                top_k=10  # Get 10 best chunks
            )

            if not retrieved_chunks:
                logger.warning("No relevant chunks found.")
                print("\n🤖 Answer:\n   Sorry, I couldn't find any relevant information.\n")
                continue

            # --- 3. Find Answer in Chunks ---
            logger.info("Passing chunks to Reader model...")
            best_answer = "Could not find a specific answer."
            best_score = 0.0
            
            contexts = []
            sources = []

            for chunk in retrieved_chunks:
                # This correctly parses the nested metadata
                metadata = chunk.get('metadata', {})
                context = metadata.get('text', '')
                source = metadata.get('source', 'N/A')
                page = metadata.get('page', 'N/A')

                contexts.append(context)
                sources.append({"source": source, "page": page, "snippet": context})
            
            # Find the single best answer from all retrieved contexts
            for context in contexts:
                answer = qa_engine.find_answer(query, context)
                if answer['score'] > best_score:
                    best_score = answer['score']
                    best_answer = answer['answer']

            # --- 4. Display Results ---
            print("\n🤖 Answer:")
            print(f"   {best_answer}")
            print(f"   (Confidence: {best_score:.2%})")

            print("\n📚 Sources:")
            # Display sources from the original retrieved chunks
            for i, src in enumerate(sources[:3], 1): # Show top 3
                print(f"   [{i}] Source: {src['source']} (Page {src['page']})")
                print(f"       Snippet: \"{src['snippet'][:100]}...\"")
            
            print("\n" + "-"*50)

        except (KeyboardInterrupt, EOFError):
            logger.info("\n👋 Goodbye!")
            break

if __name__ == "__main__":
    main()