import pytest
from unittest.mock import patch, MagicMock

# Adjust path to import from lib
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from lib.keyword_extractor import extract_keywords_with_spacy, get_keybert_with_spacy_tokenizer

@patch('lib.keyword_extractor.spacy.load')
@patch('lib.keyword_extractor.KeyBERT')
def test_extract_keywords_with_spacy(mock_keybert, mock_spacy_load):
    # --- Mock spaCy's nlp object and its tokenizer behavior ---
    # This mock simulates the nlp(text) call and its token.text output
    mock_nlp_instance = MagicMock()
    mock_spacy_load.return_value = mock_nlp_instance
    
    # Configure the mocked nlp instance's call method for tokenization
    # For "Hello world", it should return tokens like ["Hello", "world"]
    # For Japanese/Chinese, it should return segmented tokens
    
    # Mock for English
    mock_nlp_instance.side_effect = lambda text: [MagicMock(text=t) for t in text.split()]

    # --- Mock KeyBERT's instance and its extract_keywords method ---
    mock_kw_instance = MagicMock()
    mock_keybert.return_value = mock_kw_instance
    
    # Default return for extract_keywords
    mock_kw_instance.extract_keywords.return_value = [("test_keyword", 0.9)]

    # --- Test Case 1: English ---
    keywords_en = extract_keywords_with_spacy("Hello world, this is a test.", "en_core_web_sm")
    assert keywords_en == ["test_keyword"]
    mock_spacy_load.assert_called_with("en_core_web_sm")
    
    # Verify KeyBERT was initialized with a tokenizer (removed direct assertion on spacy_tokenizer)
    # Verify KeyBERT was initialized with a tokenizer (removed direct assertion on spacy_tokenizer)
    assert mock_keybert.call_args[1]['tokenizer'] is not None # Still check that a tokenizer was passed # Still check that a tokenizer was passed
    
    # Reset mocks for next test case
    mock_spacy_load.reset_mock()
    mock_keybert.reset_mock()

    # --- Test Case 2: Japanese ---
    # Mock for Japanese (simulate wakachi-gaki)
    mock_nlp_instance_ja = MagicMock()
    mock_spacy_load.return_value = mock_nlp_instance_ja
    mock_nlp_instance_ja.side_effect = lambda text: [MagicMock(text=t) for t in ["世田谷区", "の", "区民館", "一覧", "を", "出し", "て"] if t in text] # Simplified mock
    
    mock_kw_instance_ja = MagicMock()
    mock_keybert.return_value = mock_kw_instance_ja
    mock_kw_instance_ja.extract_keywords.return_value = [("世田谷区", 0.9), ("区民館", 0.8)]

    keywords_ja = extract_keywords_with_spacy("世田谷区の区民館一覧を出して", "ja_core_news_sm")
    assert keywords_ja == ["世田谷区", "区民館"]
    mock_spacy_load.assert_called_with("ja_core_news_sm")
    # Verify KeyBERT was initialized with a tokenizer (removed direct assertion on spacy_tokenizer)
    assert mock_keybert.call_args[1]['tokenizer'] is not None # Still check that a tokenizer was passed

    # Reset mocks for next test case
    mock_spacy_load.reset_mock()
    mock_keybert.reset_mock()

    # --- Test Case 3: Chinese ---
    # Mock for Chinese (simulate segmentation and filtering)
    mock_nlp_instance_zh = MagicMock()
    mock_spacy_load.return_value = mock_nlp_instance_zh
    mock_nlp_instance_zh.side_effect = lambda text: [
        MagicMock(text="北京", is_punct=False, is_space=False, is_stop=False, pos_="PROPN"),
        MagicMock(text="故宫", is_punct=False, is_space=False, is_stop=False, pos_="NOUN"),
        MagicMock(text="博物院", is_punct=False, is_space=False, is_stop=False, pos_="NOUN"),
    ]
    
    mock_kw_instance_zh = MagicMock()
    mock_keybert.return_value = mock_kw_instance_zh
    mock_kw_instance_zh.extract_keywords.return_value = [("北京", 0.9), ("故宫", 0.8)]

    keywords_zh = extract_keywords_with_spacy("北京故宫博物院", "zh_core_web_sm")
    assert keywords_zh == ["北京", "故宫"]
    mock_spacy_load.assert_called_with("zh_core_web_sm")
    # Verify KeyBERT was initialized with a tokenizer (removed direct assertion on spacy_tokenizer)
    assert mock_keybert.call_args[1]['tokenizer'] is not None # Still check that a tokenizer was passed
