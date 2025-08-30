import pytest
import os
import sqlite3
import numpy as np
from unittest.mock import patch, MagicMock
from lib.retriever import HybridRetriever

class TestHybridRetriever:
    @classmethod
    def setup_class(cls):
        os.environ['OPENAI_API_KEY'] = 'test-key'
        os.environ['DB_PATH'] = ':memory:'

    def setup_method(self):
        with patch('lib.retriever.get_db_connection') as mock_conn:
            mock_conn.return_value = MagicMock()
            self.retriever = HybridRetriever()

    # To run this test, you need to be in the project root and run `pytest`
    # Make sure to add the project root to the python path
    import sys
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

    # Mock data
    MOCK_DOCS = [
        {"id": 1, "source": "doc1.txt", "chunk_num": 1, "content": "This is a test about Gemini models."},
        {"id": 2, "source": "doc2.txt", "chunk_num": 1, "content": "Another test document about OpenAI and GPT-4."},
        {"id": 3, "source": "doc3.txt", "chunk_num": 1, "content": "A document containing the number 2024 and proper noun Google."},
    ]

    # Patch the connection object at a higher level to mock its methods
    @patch('sqlite3.connect')
    @patch('lib.retriever.OpenAIEmbeddings')
    @patch('lib.retriever.KeyBERT') # Patch KeyBERT here
    @patch('lib.retriever.spacy.load') # Patch spacy.load here
    @patch('lib.retriever.HybridRetriever._vec_search') # Patch internal method
    @patch('lib.retriever.HybridRetriever._fts_search') # Patch internal method
    def test_hybrid_retriever_search(self, mock_fts_search, mock_vec_search, mock_spacy_load, 
                                   mock_keybert, mock_openai_embeddings, mock_sqlite_connect):
        """Tests the main search functionality of the HybridRetriever."""
        # Arrange
        
        # 1. Mock the database connection and its cursor
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_sqlite_connect.return_value = mock_conn
        mock_conn.cursor.return_value = mock_cursor
        
        # Mock the load_extension call on the connection object
        mock_conn.load_extension = MagicMock()

        # 2. Mock the spaCy and KeyBERT models that are loaded in HybridRetriever.__init__
        mock_nlp_instance = MagicMock()
        mock_spacy_load.return_value = mock_nlp_instance
        # Configure the mocked nlp instance's call method for tokenization (used in cross-modal weighting)
        mock_nlp_instance.return_value = [MagicMock(text="gemini", pos_="PROPN")]

        mock_kw_instance = MagicMock()
        # KeyBERT is initialized with a tokenizer, so mock its constructor to return a mock instance
        mock_keybert.return_value = mock_kw_instance
        # Configure the mocked KeyBERT instance's extract_keywords method
        mock_kw_instance.extract_keywords.return_value = [("gemini", 0.9)]

        # 3. Mock the embedding model
        mock_embed_instance = MagicMock()
        mock_embed_instance.embed_query.return_value = np.array([0.1, 0.2, 0.31])
        mock_openai_embeddings.return_value = mock_embed_instance

        # 4. Mock the internal search methods to return expected document dictionaries
        mock_vec_search.return_value = [
            {'id': 1, 'source': 'doc1.txt', 'chunk_num': 1, 'content': 'This is a test about Gemini models.', 'distance': 0.01}
        ]
        mock_fts_search.return_value = [
            {'id': 1, 'source': 'doc1.txt', 'chunk_num': 1, 'content': 'This is a test about Gemini models.', 'rank': 1.0}
        ]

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
        # _vec_search and _fts_search are now mocked directly, so no cursor.execute calls
        # Instead, check that the mocked internal methods were called
        mock_vec_search.assert_called_once()
        mock_fts_search.assert_called_once()

        print(f"\nTest Passed. Top result: {top_result['content']}")
    
    def test_language_detection_and_model_loading(self):
        """Test language detection and appropriate model loading for different languages."""
        with patch('sqlite3.connect') as mock_connect, \
             patch('lib.retriever.OpenAIEmbeddings') as mock_embeddings, \
             patch('lib.retriever.detect') as mock_detect, \
             patch('spacy.load') as mock_spacy_load:
            
            # Configure connection mock
            mock_conn = MagicMock()
            mock_conn.cursor.return_value = MagicMock()
            mock_connect.return_value = mock_conn
            
            # Configure embeddings mock
            mock_embed = MagicMock()
            mock_embeddings.return_value = mock_embed
            mock_embed.embed_query.return_value = [0.1] * 10

            test_cases = [
                {
                    'query': 'What is GPT-4?',
                    'lang': 'en',
                    'model': 'en_core_web_sm',
                    'tokens': ['GPT-4'],
                },
                {
                    'query': '人工知能について教えてください',
                    'lang': 'ja',
                    'model': 'ja_core_news_sm',
                    'tokens': ['人工知能'],
                },
                {
                    'query': '谈谈机器学习的应用',
                    'lang': 'zh',
                    'model': 'zh_core_web_sm',
                    'tokens': ['机器学习'],
                }
            ]

            for case in test_cases:
                # Reset mocks for each test case
                mock_detect.reset_mock()
                mock_spacy_load.reset_mock()

                # Configure language detection
                mock_detect.return_value = case['lang']

                # Configure spaCy model mock
                mock_nlp = MagicMock()
                mock_doc = MagicMock()
                mock_tokens = [MagicMock(text=token, pos_="NOUN") for token in case['tokens']]
                mock_doc.__iter__.return_value = mock_tokens
                mock_nlp.return_value = mock_doc
                mock_spacy_load.return_value = mock_nlp

                # Initialize retriever
                retriever = HybridRetriever()
                
                # Test search with the query
                result = retriever.search(case['query'])

                # Assertions
                mock_detect.assert_called_once_with(case['query'])
                mock_spacy_load.assert_called_once_with(case['model'])
                assert result['keywords'] is not None
                assert case['lang'] in retriever._spacy_models

    def test_language_model_caching(self):
        """Test that language models are properly cached and reused."""
        with patch('sqlite3.connect') as mock_connect, \
             patch('lib.retriever.OpenAIEmbeddings') as mock_embeddings, \
             patch('lib.retriever.detect') as mock_detect, \
             patch('spacy.load') as mock_spacy_load:
            
            # Basic setup
            mock_connect.return_value = MagicMock()
            mock_embeddings.return_value = MagicMock()
            mock_detect.return_value = 'en'
            mock_spacy_load.return_value = MagicMock()

            retriever = HybridRetriever()
            
            # First search should load model
            retriever.search("What is AI?")
            assert mock_spacy_load.call_count == 1

            # Second search with same language should use cached model
            retriever.search("What is ML?")
            assert mock_spacy_load.call_count == 1  # Still 1, not 2

            # Different language should load new model
            mock_detect.return_value = 'ja'
            retriever.search("AIについて")
            assert mock_spacy_load.call_count == 2  # Now 2

    def test_mixed_language_handling(self):
        """Test handling of text with mixed languages."""
        with patch('sqlite3.connect') as mock_connect, \
             patch('lib.retriever.OpenAIEmbeddings') as mock_embeddings, \
             patch('lib.retriever.detect') as mock_detect, \
             patch('spacy.load') as mock_spacy_load:
            
            mock_connect.return_value = MagicMock()
            mock_embeddings.return_value = MagicMock()
            
            # Setup spaCy mock to handle mixed language
            mock_nlp = MagicMock()
            mock_doc = MagicMock()
            mock_doc.__iter__.return_value = [
                MagicMock(text="GPT", pos_="PROPN"),
                MagicMock(text="人工知能", pos_="NOUN")
            ]
            mock_nlp.return_value = mock_doc
            mock_spacy_load.return_value = mock_nlp

            # Test with mixed language query
            retriever = HybridRetriever()
            mock_detect.return_value = 'en'  # Primary language detected
            
            result = retriever.search("GPT and 人工知能")
            
            # Verify proper handling
            assert mock_detect.call_count == 1
            assert mock_spacy_load.call_count == 1
            assert result['keywords'] is not None
if __name__ == "__main__":
    pytest.main(["-v", __file__])
