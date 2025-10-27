import os

class Settings:
    """
    Holds all application settings.
    """
    
    # --- Base Paths ---
    # The folder where all database files will be stored.
    DB_FILE_PATH: str = "outputs"
    
    # --- Database Names ---
    # The name of the SQLite database file.
    DB_NAME: str = "metadata_store.db"
    
    # The name of the FAISS index file.
    INDEX_NAME: str = "my_policy_docs"
    
    # The name of the SQL table inside the database.
    TABLE_NAME: str = "document_chunks"

    # --- Full, Combined Paths ---
    # These are the new variables that main.py and build_database.py need.
    
    # Full path to the SQLite DB file (e.g., "outputs/metadata_store.db")
    DB_PATH: str = os.path.join(DB_FILE_PATH, DB_NAME)
    
    # Full path to the FAISS index file (e.g., "outputs/my_policy_docs.faiss")
    FAISS_INDEX_PATH: str = os.path.join(DB_FILE_PATH, f"{INDEX_NAME}.faiss")

# Create a single settings object to be imported by other modules
settings = Settings()

    

