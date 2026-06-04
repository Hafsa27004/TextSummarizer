"""
Text Preprocessing Module
Handles cleaning, segmentation, and tokenization of input text
"""

import re
from typing import List, Tuple, Set


class TextPreprocessor:
    """Text preprocessing pipeline for summarization"""
    
    def __init__(self):
        self.stopwords = self._load_stopwords()
        
    def _load_stopwords(self) -> Set[str]:
        """Load English stopwords list"""
        stopwords = {
            'a', 'an', 'and', 'the', 'of', 'to', 'in', 'for', 'on', 'with', 
            'at', 'by', 'from', 'up', 'down', 'off', 'over', 'under', 'again',
            'further', 'then', 'once', 'here', 'there', 'all', 'any', 'both',
            'each', 'few', 'more', 'most', 'other', 'some', 'such', 'no', 'nor',
            'not', 'only', 'own', 'same', 'so', 'than', 'that', 'then', 'these',
            'those', 'through', 'until', 'unto', 'upon', 'with', 'without', 'after',
            'before', 'above', 'below', 'between', 'during', 'without', 'against',
            'between', 'through', 'during', 'without', 'before', 'behind', 'below',
            'beneath', 'beside', 'between', 'beyond', 'but', 'by', 'despite', 'except',
            'for', 'from', 'given', 'in', 'inside', 'into', 'like', 'near', 'of',
            'off', 'on', 'onto', 'out', 'outside', 'over', 'past', 'since', 'through',
            'throughout', 'to', 'toward', 'under', 'until', 'up', 'upon', 'with',
            'within', 'without', 'is', 'am', 'are', 'was', 'were', 'be', 'been',
            'being', 'have', 'has', 'had', 'having', 'do', 'does', 'did', 'doing',
            'will', 'would', 'shall', 'should', 'may', 'might', 'must', 'can', 'could',
            'i', 'you', 'he', 'she', 'it', 'we', 'they', 'me', 'him', 'her', 'us',
            'them', 'my', 'your', 'his', 'her', 'its', 'our', 'their', 'what', 'which',
            'who', 'whom', 'this', 'that', 'these', 'those'
        }
        return stopwords
    
    def clean_text(self, text: str) -> str:
        """Clean raw text input"""
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'[^a-zA-Z0-9\s\.\,\!\?\;\:\'\"\-]', ' ', text)
        text = text.strip()
        text = re.sub(r'\s+', ' ', text)
        return text
    
    def segment_sentences(self, text: str) -> List[str]:
        """Split text into sentences"""
        sentence_delimiters = r'[\.\?\!\;\:\n]+'
        sentences = re.split(sentence_delimiters, text)
        sentences = [s.strip() for s in sentences if s.strip() and len(s.strip()) > 10]
        return sentences
    
    def tokenize(self, text: str) -> List[str]:
        """Tokenize text into words"""
        words = re.findall(r'\b[a-zA-Z]+\b', text.lower())
        tokens = [w for w in words if w not in self.stopwords and len(w) >= 3]
        return tokens
    
    def extract_keywords_tfidf(self, text: str) -> dict:
        """Extract keywords with TF-IDF style weighting"""
        from sklearn.feature_extraction.text import TfidfVectorizer
        
        sentences = self.segment_sentences(text)
        if len(sentences) < 2:
            return {}
        
        vectorizer = TfidfVectorizer(stop_words='english', max_features=100)
        tfidf_matrix = vectorizer.fit_transform(sentences)
        feature_names = vectorizer.get_feature_names_out()
        
        keyword_weights = {}
        for i, word in enumerate(feature_names):
            weight = tfidf_matrix[:, i].mean()
            if weight > 0:
                keyword_weights[word] = weight
        
        return keyword_weights
    
    def highlight_keywords_in_text(self, text: str, keywords: List[str]) -> str:
        """Highlight keywords in text with HTML spans"""
        highlighted = text
        for keyword in keywords:
            pattern = r'\b(' + re.escape(keyword) + r')\b'
            highlighted = re.sub(pattern, r'<span class="highlight-keyword">\1</span>', highlighted, flags=re.IGNORECASE)
        return highlighted