import os
import torch
import logging
from transformers import pipeline, AutoTokenizer, AutoModelForQuestionAnswering
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Any

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class QAEngine:
    """
    Handles the loading of AI models (Embedder and Reader) and provides
    functions to use them.
    """
    def __init__(self):
        logger.info(f"Initializing QAEngine on {self.get_device()}...")
        
        # --- THIS IS THE MODEL UPGRADE ---
        # We are swapping the "base" model for a "large" model.
        # This model is bigger and much better at understanding context.
        embedder_model_name = 'all-mpnet-base-v2'
        reader_model_name = 'deepset/roberta-large-squad2'
        
        self.embedder = self.load_embedder(embedder_model_name)
        self.reader_pipeline = self.load_reader(reader_model_name)
        logger.info("AI models loaded successfully.")

    def get_device(self) -> str:
        """Checks if GPU is available."""
        device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Device set to use {device}")
        return device

    def load_embedder(self, model_name: str) -> SentenceTransformer:
        """Loads the Sentence Transformer model for embeddings."""
        logger.info(f"Loading embedder model: {model_name}...")
        return SentenceTransformer(model_name, device=self.get_device())

    def load_reader(self, model_name: str) -> pipeline:
        """Loads the QA-Reader model and tokenizer."""
        logger.info(f"Loading reader model: {model_name}...")
        return pipeline(
            "question-answering", 
            model=model_name, 
            tokenizer=model_name,
            device=0 if self.get_device() == "cuda" else -1
        )

    def get_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Creates vector embeddings for a list of texts."""
        embeddings = self.embedder.encode(
            texts, 
            show_progress_bar=True,
            batch_size=32  # You can adjust this batch size
        )
        return embeddings.tolist()

    def find_answer(self, question: str, context: str) -> Dict[str, Any]:
        """Uses the Reader model to find an answer within a given context."""
        return self.reader_pipeline(question=question, context=context)