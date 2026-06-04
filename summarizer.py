"""
Main Summarization Module
Implements extractive and abstractive summarization
"""

from typing import List, Dict, Optional
from .preprocessor import TextPreprocessor
import re
import math


class ExtractiveSummarizer:
    """Extractive summarizer using TF-IDF with positional bonuses"""
    
    def __init__(self, redundancy_threshold: float = 0.7):
        self.preprocessor = TextPreprocessor()
        self.redundancy_threshold = redundancy_threshold
    
    def _calculate_tfidf_keywords(self, text: str, top_k: int = 50) -> Dict[str, float]:
        """Calculate TF-IDF weights for keywords"""
        keywords = self.preprocessor.extract_keywords_tfidf(text)
        return {word: weight for word, weight in keywords}
    
    def _calculate_sentence_scores(self, sentences: List[str], keyword_weights: Dict[str, float]) -> Dict[str, float]:
        """Calculate importance scores for each sentence"""
        sentence_scores = {}
        
        for i, sentence in enumerate(sentences):
            tokens = self.preprocessor.tokenize(sentence)
            
            if not tokens:
                sentence_scores[sentence] = 0
                continue
            
            total_weight = 0
            matched_words = 0
            
            for token in tokens:
                if token in keyword_weights:
                    total_weight += keyword_weights[token]
                    matched_words += 1
            
            if matched_words > 0:
                base_score = total_weight / len(tokens)
            else:
                base_score = 0
            
            position_bonus = 1.0
            if i == 0:
                position_bonus = 1.3
            elif i == len(sentences) - 1:
                position_bonus = 1.15
            
            length_penalty = 1.0
            if len(sentence) < 20:
                length_penalty = 0.5
            elif len(sentence) < 40:
                length_penalty = 0.8
            
            final_score = base_score * position_bonus * length_penalty
            sentence_scores[sentence] = final_score
        
        return sentence_scores
    
    def _calculate_cosine_similarity(self, sent1: str, sent2: str) -> float:
        """Calculate cosine similarity between two sentences"""
        tokens1 = set(self.preprocessor.tokenize(sent1))
        tokens2 = set(self.preprocessor.tokenize(sent2))
        
        if not tokens1 or not tokens2:
            return 0
        
        intersection = tokens1.intersection(tokens2)
        denominator = math.sqrt(len(tokens1)) * math.sqrt(len(tokens2))
        if denominator == 0:
            return 0
        
        return len(intersection) / denominator
    
    def _remove_redundant_sentences(self, selected_sentences: List[str]) -> List[str]:
        """Remove redundant sentences based on similarity threshold"""
        if len(selected_sentences) <= 1:
            return selected_sentences
        
        filtered = []
        for sent in selected_sentences:
            is_redundant = False
            for existing in filtered:
                similarity = self._calculate_cosine_similarity(sent, existing)
                if similarity > self.redundancy_threshold:
                    is_redundant = True
                    break
            if not is_redundant:
                filtered.append(sent)
        
        return filtered
    
    def get_important_words_with_scores(self, text: str, top_k: int = 15) -> List[tuple]:
        """Get important words with their scores for highlighting"""
        cleaned = self.preprocessor.clean_text(text)
        keyword_weights = self.preprocessor.extract_keywords_tfidf(cleaned)
        
        if not keyword_weights:
            tokens = self.preprocessor.tokenize(cleaned)
            from collections import Counter
            keyword_weights = dict(Counter(tokens).most_common(20))
        
        sorted_keywords = sorted(keyword_weights.items(), key=lambda x: x[1], reverse=True)
        return sorted_keywords[:top_k]
    
    def summarize(self, text: str, ratio: float = 0.3, max_sentences: Optional[int] = None) -> str:
        """Generate extractive summary"""
        if not text or len(text.strip()) < 50:
            return "Input text is too short. Minimum 50 characters required."
        
        cleaned = self.preprocessor.clean_text(text)
        sentences = self.preprocessor.segment_sentences(cleaned)
        
        if len(sentences) < 3:
            return "Text has too few sentences for meaningful summarization."
        
        keyword_weights = self.preprocessor.extract_keywords_tfidf(cleaned)
        
        if not keyword_weights:
            keyword_weights = {}
            for sent in sentences:
                tokens = self.preprocessor.tokenize(sent)
                for token in tokens:
                    keyword_weights[token] = keyword_weights.get(token, 0) + 1
        
        sentence_scores = self._calculate_sentence_scores(sentences, keyword_weights)
        
        if max_sentences:
            num_sentences = min(max_sentences, len(sentences))
        else:
            num_sentences = max(1, int(len(sentences) * ratio))
        
        sorted_sentences = sorted(sentence_scores.items(), key=lambda x: x[1], reverse=True)
        top_sentences = [sent for sent, score in sorted_sentences[:num_sentences]]
        
        unique_sentences = self._remove_redundant_sentences(top_sentences)
        original_order = [sent for sent in sentences if sent in unique_sentences]
        
        summary = '. '.join(original_order)
        if summary and not summary.endswith('.'):
            summary += '.'
        
        return summary
    
    def extract_keywords(self, text: str, top_k: int = 10) -> List[str]:
        """Extract top keywords from text"""
        cleaned = self.preprocessor.clean_text(text)
        keyword_weights = self.preprocessor.extract_keywords_tfidf(cleaned)
        
        if not keyword_weights:
            tokens = self.preprocessor.tokenize(cleaned)
            from collections import Counter
            keyword_weights = dict(Counter(tokens).most_common(20))
        
        sorted_keywords = sorted(keyword_weights.items(), key=lambda x: x[1], reverse=True)
        return [word for word, weight in sorted_keywords[:top_k]]


class AbstractiveSummarizer:
    """Abstractive summarizer using sentence fusion"""
    
    def __init__(self):
        self.preprocessor = TextPreprocessor()
    
    def _fuse_sentences(self, sentences: List[str], ratio: float) -> str:
        """Create abstractive summary by fusing and rephrasing sentences"""
        if len(sentences) < 2:
            return sentences[0] if sentences else ""
        
        num_sentences = max(1, int(len(sentences) * ratio))
        important_sentences = sentences[:num_sentences]
        combined = ' '.join(important_sentences)
        combined = combined.replace('  ', ' ')
        
        return combined
    
    def summarize(self, text: str, ratio: float = 0.3) -> str:
        """Generate abstractive summary"""
        if not text or len(text.strip()) < 50:
            return "Input text is too short. Minimum 50 characters required."
        
        cleaned = self.preprocessor.clean_text(text)
        sentences = self.preprocessor.segment_sentences(cleaned)
        
        if len(sentences) < 3:
            return text
        
        keyword_weights = self.preprocessor.extract_keywords_tfidf(cleaned)
        
        sentence_scores = {}
        for i, sentence in enumerate(sentences):
            tokens = self.preprocessor.tokenize(sentence)
            if not tokens:
                sentence_scores[sentence] = 0
                continue
            
            score = 0
            for token in tokens:
                if token in keyword_weights:
                    score += keyword_weights[token]
            
            if i == 0:
                score *= 1.3
            elif i == len(sentences) - 1:
                score *= 1.15
            
            sentence_scores[sentence] = score
        
        sorted_sentences = sorted(sentence_scores.items(), key=lambda x: x[1], reverse=True)
        num_sentences = max(1, int(len(sentences) * ratio))
        top_sentences = [sent for sent, score in sorted_sentences[:num_sentences]]
        original_order = [sent for sent in sentences if sent in top_sentences]
        summary = self._fuse_sentences(original_order, ratio)
        
        if len(summary) > len(text) * ratio * 1.5:
            summary = '. '.join(original_order[:num_sentences])
        
        if summary and not summary.endswith('.'):
            summary += '.'
        
        return summary