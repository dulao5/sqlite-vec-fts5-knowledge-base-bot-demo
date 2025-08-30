import pytest
import os
import sqlite3
import numpy as np
from unittest.mock import patch, MagicMock

# To run this test, you need to be in the project root and run `pytest`
# Make sure to add the project root to the python path
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from lib.retriever import HybridRetriever

# Mock data
MOCK_DOCS = [
    {"id": 1, "source": "doc1.txt", "content": "This is a test about Gemini models."},
    {"id": 2, "source": "doc2.txt", "content": "Another test document about OpenAI and GPT-4."},
    {"id": 3, "source": "doc3.txt", "content": "A document containing the number 2024 and proper noun Google."},
]
MOCK_EMBEDDINGS = {
    "This is a test about Gemini models.": np.array([0.1, 0.2, 0.3]),
    "Another test document about OpenAI and GPT-4.": np.array([0.4, 0.5, 0.6]),
    "A document containing the number 2024 and proper noun Google.": np.array([0.7, 0.8, 0.9]),
}

@pytest.fixture
def db_connection():
    """Fixture to set up an in-memory SQLite database for testing."""
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.enable_load_extension(True)
    
    # Mock the VSS extension loading
    # In a real test environment with the extension, this wouldn't be needed
    with patch('sqlite_vss.load') as mock_load:
        mock_load.return_value = True
        
        cursor = conn.cursor()
        # Create tables
        cursor.execute("CREATE TABLE documents (id INTEGER PRIMARY KEY, source TEXT, content TEXT)")
        cursor.execute("CREATE VIRTUAL TABLE documents_fts USING fts5(content, content_rowid='id')")
        cursor.execute("CREATE VIRTUAL TABLE documents_vss USING vss0(embedding(3))")
        
        # Insert mock data
        for doc in MOCK_DOCS:
            cursor.execute("INSERT INTO documents (id, source, content) VALUES (?, ?, ?)", (doc['id'], doc['source'], doc['content']))
            cursor.execute("INSERT INTO documents_fts (rowid, content) VALUES (?, ?)", (doc['id'], doc['content']))
            embedding = MOCK_EMBEDDINGS[doc['content']]
            # Mock ndarray_to_blob since we don't have the real vss module
            with patch('sqlite_vss.ndarray_to_blob', return_value=embedding.tobytes()) as mock_blob:
                 cursor.execute("INSERT INTO documents_vss (rowid, embedding) VALUES (?, ?)", (doc['id'], mock_blob(embedding)))

        conn.commit()
        yield conn
        conn.close()

@patch('lib.retriever.get_db_connection')
@patch('lib.retriever.OpenAIEmbeddings')
@patch('lib.retriever.KeyBERT')
@patch('lib.retriever.spacy.load')
def test_hybrid_retriever_search(mock_spacy_load, mock_keybert, mock_openai_embeddings, mock_get_db_conn, db_connection):
    """Tests the main search functionality of the HybridRetriever."""
    # Arrange
    mock_get_db_conn.return_value = db_connection
    
    # Mock OpenAIEmbeddings
    mock_embed_instance = MagicMock()
    mock_embed_instance.embed_query.return_value = np.array([0.1, 0.2, 0.31]) # Close to doc 1
    mock_openai_embeddings.return_value = mock_embed_instance
    
    # Mock KeyBERT
    mock_kw_instance = MagicMock()
    mock_kw_instance.extract_keywords.return_value = [("gemini", 0.9)]
    mock_keybert.return_value = mock_kw_instance
    
    # Mock spaCy
    mock_nlp = MagicMock()
    mock_token = MagicMock()
    mock_token.text = "gemini"
    mock_token.pos_ = "PROPN"
    mock_nlp.return_value = [mock_token]
    mock_spacy_load.return_value = mock_nlp

    # Act
    retriever = HybridRetriever()
    results, context = retriever.search("What is Gemini?")

    # Assert
    assert len(results) > 0
    assert isinstance(context, str)
    
    # Check that the top result is the one we expect
    top_result = results[0]
    assert top_result['id'] == 1
    assert "Gemini" in top_result['content']
    assert "Sources: [doc1.txt]" in context or "Sources: [doc2.txt]" in context # Order can vary
    
    print(f"\nTest Passed. Top result: {top_result['content']}")
    print(f"Generated Context: {context}")

if __name__ == "__main__":
    pytest.main()
