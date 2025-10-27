import re
import unicodedata
from typing import List, Dict, Any

def preprocess_text(text: str) -> str:
    """
    Applies a series of cleaning steps to raw text.

    - Normalizes unicode characters.
    - Removes common OCR artifacts like page numbers and headers.
    - Handles hyphenation across line breaks.
    - Removes URLs and email addresses.
    - Collapses excessive whitespace into single spaces.
    """
    if not isinstance(text, str):
        return ""

    # 1. Normalize unicode characters (e.g., fancy quotes to standard quotes)
    text = unicodedata.normalize("NFKC", text)

    # 2. De-hyphenate words split across lines (e.g., "manage-\nment" -> "management")
    text = re.sub(r'(\w+)-\s*\n\s*(\w+)', r'\1\2', text)

    # 3. Remove common headers/footers (customize patterns as needed)
    text = re.sub(r'Page\s*\d+(\s*of\s*\d+)?', '', text, flags=re.IGNORECASE)
    text = re.sub(r'CONFIDENTIAL', '', text, flags=re.IGNORECASE)

    # 4. Remove URLs and email addresses
    text = re.sub(r'https?://\S+|www\.\S+', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\S+@\S+', '', text)

    # 5. Collapse all whitespace (newlines, tabs, multiple spaces) into a single space
    text = re.sub(r'\s+', ' ', text)

    return text.strip()


def chunk_document(doc: Dict[str, Any], chunk_size: int = 250, overlap: int = 50) -> List[Dict[str, Any]]:
    """
    Cleans and splits a document's pages into smaller, overlapping chunks.

    Args:
        doc (Dict): A parsed document dictionary with a 'pages' list.
        chunk_size (int): The target number of words per chunk.
        overlap (int): The number of words to overlap between consecutive chunks.

    Returns:
        A list of chunk dictionaries, ready for the QA system.
    """
    all_chunks = []

    for page in doc.get("pages", []):
        page_text = page.get("text", "")
        if not page_text:
            continue

        # Clean the text of the entire page first
        cleaned_text = preprocess_text(page_text)
        words = cleaned_text.split()

        if not words:
            continue

        # Create overlapping chunks from the words on the page
        start_index = 0
        while start_index < len(words):
            end_index = start_index + chunk_size
            chunk_words = words[start_index:end_index]
            
            all_chunks.append({
                "text": " ".join(chunk_words),
                "page_num": page.get("page_num"),
                "source_file": doc.get("file")
            })
            
            # Move the start index forward for the next chunk
            start_index += (chunk_size - overlap)
            
    return all_chunks

