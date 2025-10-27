import sqlite3
import os
import json
from config import settings  # Import the correct settings object

class FAISSMetadataStore:
    # --- CHANGED ---
    # Use the new, simpler variables from the config.py file
    db_path = settings.DB_PATH
    table_name = settings.TABLE_NAME
    
    # Get the directory path to ensure it exists
    db_dir = os.path.dirname(db_path)
    os.makedirs(db_dir, exist_ok=True)
    # --- END CHANGE ---

    @classmethod
    def init_metadata_store(cls):
        """Initialize metadata table if not exists."""
        conn = sqlite3.connect(cls.db_path)
        cursor = conn.cursor()
        cursor.execute(f'''
            CREATE TABLE IF NOT EXISTS {cls.table_name} (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                index_name VARCHAR(100),
                index_val INT,
                metadata TEXT
            )
        ''')
        conn.commit()
        conn.close()

    @classmethod
    def clear_metadata_store(cls):
        """Delete all rows in the metadata store."""
        try:
            cls.init_metadata_store()
            conn = sqlite3.connect(cls.db_path)
            cursor = conn.cursor()
            cursor.execute(f"DELETE FROM {cls.table_name}")
            conn.commit()
            conn.close()
            return {"message": "SQLite metadata store cleared successfully."}
        except Exception as e:
            raise RuntimeError(f"Failed to clear metadata store: {str(e)}") from e

    @classmethod
    def clear_metadata_by_index_name(cls, index_name: str):
        """Delete all rows matching the index_name."""
        try:
            cls.init_metadata_store()
            conn = sqlite3.connect(cls.db_path)
            cursor = conn.cursor()
            cursor.execute(f"DELETE FROM {cls.table_name} WHERE index_name = ?", (index_name,))
            conn.commit()
            conn.close()
            print(f"Metadata with index_name '{index_name}' deleted successfully.")
        except Exception as e:
            raise RuntimeError(f"Failed to delete metadata for index_name '{index_name}': {str(e)}") from e
        return "success"

    @classmethod
    def add_metadata(cls, index_name: str, index_val: int, metadata: dict):
        """Insert metadata row as JSON."""
        try:
            cls.init_metadata_store()
            conn = sqlite3.connect(cls.db_path)
            cursor = conn.cursor()
            metadata_json = json.dumps(metadata)
            cursor.execute(
                f"INSERT INTO {cls.table_name} (index_name, index_val, metadata) VALUES (?, ?, ?)",
                (index_name, index_val, metadata_json)
            )
            conn.commit()
            conn.close()
        except Exception as e:
            raise RuntimeError(f"Failed to insert metadata: {str(e)}") from e

    @classmethod
    def find_metadata_by_index_name_and_index_val(cls, index_name: str, index_val: int):
        """Retrieve metadata rows for given index_name and index_val."""
        try:
            cls.init_metadata_store()
            conn = sqlite3.connect(cls.db_path)
            cursor = conn.cursor()
            cursor.execute(
                f"SELECT metadata FROM {cls.table_name} WHERE index_name = ? AND index_val = ?",
                (index_name, int(index_val))
            )
            result = cursor.fetchall()
            conn.close()
            return [row[0] for row in result]
        except Exception as e:
            raise RuntimeError(
                f"Failed to search metadata for index_name='{index_name}' and index_val='{index_val}': {str(e)}"
            ) from e

    @classmethod
    def find_index_vals_by_metadata(cls, metadata_fragment: str):
        """Search index_val where metadata contains given fragment."""
        try:
            cls.init_metadata_store()
            conn = sqlite3.connect(cls.db_path)
            cursor = conn.cursor()
            cursor.execute(
                f"SELECT index_val FROM {cls.table_name} WHERE metadata LIKE ?",
                (f"%{metadata_fragment}%",)
            )
            result = cursor.fetchall()
            conn.close()
            return [row[0] for row in result]
        except Exception as e:
            raise RuntimeError(
                f"Failed to search metadata containing '{metadata_fragment}': {str(e)}"
            ) from e

