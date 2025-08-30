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

@patch('sqlite3.connect')
@patch('lib.retriever.OpenAIEmbeddings')
@patch('lib.retriever.KeyBERT')
@patch('lib.retriever.spacy.load')
def test_hybrid_retriever_search(mock_spacy_load, mock_keybert, mock_openai_embeddings, mock_sqlite_connect):
    """Tests the main search functionality of the HybridRetriever with proper, multi-step DB mocking."""
    # Arrange
    
    # 1. Mock the database connection and its cursor
    mock_conn = MagicMock()
    mock_cursor = MagicMock()
    mock_sqlite_connect.return_value = mock_conn
    mock_conn.cursor.return_value = mock_cursor
    
    # 2. Define the return values for the mocked cursor's fetchall calls, simulating the multi-step query process.
    
    # This simulates the FIRST DB call in _vec_search: `SELECT v.rowid, v.distance ...`
    vec_rowid_results = [
        {'rowid': 1, 'distance': 0.01}
    ]
    
    # This simulates the SECOND DB call in _vec_search: `SELECT id, source, content, chunk_num ...`
    vec_content_results = [
        {'id': 1, 'source': 'doc1.txt', 'chunk_num': 1, 'content': 'This is a test about Gemini models.'}
    ]

    # This simulates the DB call in _fts_search
    fts_search_results = [
        {'id': 1, 'source': 'doc1.txt', 'chunk_num': 1, 'content': 'This is a test about Gemini models.', 'rank': 1.0}
    ]
    
    # The mock will return these results in sequence for each .fetchall() call
    mock_cursor.fetchall.side_effect = [vec_rowid_results, vec_content_results, fts_search_results]

    # 3. Mock the embedding and keyword models
    mock_embed_instance = MagicMock()
    mock_embed_instance.embed_query.return_value = np.array([0.1, 0.2, 0.31])
    mock_openai_embeddings.return_value = mock_embed_instance
    
    mock_kw_instance = MagicMock()
    mock_kw_instance.extract_keywords.return_value = [("gemini", 0.9)]
    mock_keybert.return_value = mock_kw_instance
    
    mock_nlp_instance = MagicMock()
    mock_spacy_load.return_value = mock_nlp_instance

    # Act
    retriever = HybridRetriever()
    details = retriever.search("What is Gemini?")

    # Assert
    assert isinstance(details, dict)
    assert "final_results" in details
    assert len(details["final_results"]) > 0
    
    top_result = details["final_results"][0]
    assert top_result['id'] == 1
    assert "Gemini" in top_result['content']
    
    # Check that the mocked DB calls were made as expected
    assert mock_sqlite_connect.call_count == 1
    # _vec_search makes 2 execute calls, _fts_search makes 1
    assert mock_cursor.execute.call_count == 3

    print(f"\nTest Passed. Top result: {top_result['content']}")

if __name__ == "__main__":
    pytest.main(["-v", __file__])