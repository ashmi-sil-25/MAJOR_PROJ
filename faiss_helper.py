import os
import faiss
import numpy as np
import json
import logging

from sqlite_store import FAISSMetadataStore
from config import settings  # Import the correct settings object

# Initialize logger
logger = logging.getLogger(__name__)

# The full path to the index file is now taken directly from settings
index_file_path = settings.FAISS_INDEX_PATH

class FAISSHelper:
    @staticmethod
    def get_index(index_name: str):
        """
        Loads the FAISS index file.
        """
        index = None
        
        if os.path.exists(index_file_path):
            index = faiss.read_index(index_file_path)
            logger.info(f"FAISS index loaded from {index_file_path}.")
        else:
            logger.info(f"No FAISS index found at {index_file_path}. Will create new if needed.")
        return index

    @staticmethod
    def create_index(dim: int):
        logger.info(f"Creating new FAISS index with dimension: {dim}")
        return faiss.IndexFlatL2(dim)

    @staticmethod
    def store_vector(index_name: str, embedding: list, metadata: dict):
        # This function stores one vector at a time.
        try:
            logger.info(f"Storing single vector in index: {index_name}")

            vec = np.array([embedding]).astype('float32')
            index = FAISSHelper.get_index(index_name)

            if index is None:
                index = FAISSHelper.create_index(len(embedding))

            index.add(vec)
            faiss.write_index(index, index_file_path)
            index_val = index.ntotal - 1

            # --- THIS IS THE FIX ---
            # Changed from logger.info to logger.debug to hide the spam
            logger.debug(
                f"Vector stored. Recording metadata: index_name={index_name}, "
                f"index_val={index_val}, metadata={metadata}"
            )
            # --- END FIX ---
            FAISSMetadataStore.add_metadata(index_name=index_name, index_val=index_val, metadata=metadata)

        except Exception as e:
            logger.error(f"Failed to store vector: {str(e)}")
            raise RuntimeError(f"Failed to store vector: {str(e)}") from e

        return "success"

    @staticmethod
    def store_vectors(index_name: str, embeddings: list, metadata: list):
        logger.info(
            f"Storing batch of vectors in index: {index_name} | embeddings: {len(embeddings)} | metadata: {len(metadata)}"
        )
        try:
            vecs = np.array(embeddings).astype("float32")
            index = FAISSHelper.get_index(index_name)

            if index is None:
                index = FAISSHelper.create_index(vecs.shape[1])

            current_index_count = index.ntotal
            index.add(vecs)
            
            faiss.write_index(index, index_file_path)

            for i, meta in enumerate(metadata):
                index_val = current_index_count + i
                # --- THIS IS THE FIX ---
                # Changed from logger.info to logger.debug to hide the spam
                logger.debug(
                    f"Recording metadata: index_name={index_name}, index_val={index_val}, metadata={meta}"
                )
                # --- END FIX ---
                FAISSMetadataStore.add_metadata(index_name=index_name, index_val=index_val, metadata=meta)

        except Exception as e:
            logger.error(f"Failed to store batch of vectors: {str(e)}")
            raise RuntimeError(f"Failed to store batch of vectors: {str(e)}") from e

        return "success"

    @staticmethod
    def query_vector(index_name: str, query_embedding: list, top_k: int = 5):
        logger.info(
            f"Querying FAISS index: {index_name} | top_k={top_k}"
        )

        index = FAISSHelper.get_index(index_name)
        if index is None or index.ntotal == 0:
            logger.warning(f"No index found or index is empty for: {index_name}")
            return []

        query_vector_np = np.array(query_embedding, dtype='float32').reshape(1, -1)
        distances, indices = index.search(query_vector_np, top_k)

        logger.info(f"Distances: {distances}")
        logger.info(f"Indices: {indices}")

        results = []
        for idx, distance in zip(indices[0], distances[0]):
            logger.debug(f"Evaluating result idx={idx} | distance={distance}")
            
            metadata_list = FAISSMetadataStore.find_metadata_by_index_name_and_index_val(index_name, idx)
            logger.debug(f"Metadata: {metadata_list}##{idx}##{distance}")
            
            if metadata_list:
                metadata_json = metadata_list[0] 
                result = {
                    "index_name": index_name,
                    "index_val": int(idx),
                    "metadata": json.loads(metadata_json) if isinstance(metadata_json, str) else metadata_json, 
                    "score": float(distance)
                }
                results.append(result)
                logger.debug(f"Result added: {result}")
                
        logger.info(
            f"Querying FAISS index: {index_name} | top_k={top_k} | number_of_matched_chunks_returned={len(results)}"
        )
        return results

    @staticmethod
    def delete_index(index_name: str):
        try:
            if os.path.exists(index_file_path):
                os.remove(index_file_path)
                FAISSMetadataStore.clear_metadata_by_index_name(index_name)
                logger.info(f"FAISS index deleted: {index_file_path} and metadata cleared.")
            else:
                logger.warning(f"FAISS index file not found: {index_file_path}")
            return {"message": "FAISS index deleted successfully."}
        except Exception as e:
            logger.error(f"Failed to delete index: {str(e)}")
            raise RuntimeError(f"Failed to delete index: {str(e)}") from e

