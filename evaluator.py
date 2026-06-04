"""
Evaluation Module
Implements ROUGE metrics for summary evaluation
"""

import re
from typing import Dict, List, Tuple
from collections import Counter


class RougeEvaluator:
    """ROUGE metrics for summary evaluation"""
    
    def __init__(self):
        pass
    
    def _tokenize(self, text: str) -> List[str]:
        """Simple tokenization for evaluation"""
        text = text.lower()
        tokens = re.findall(r'\b[a-zA-Z]+\b', text)
        return tokens
    
    def _get_ngrams(self, tokens: List[str], n: int) -> List[Tuple]:
        """Generate n-grams from token list"""
        if len(tokens) < n:
            return []
        return [tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1)]
    
    def rouge_n(self, candidate: str, reference: str, n: int = 1) -> Dict[str, float]:
        """Calculate ROUGE-N score"""
        cand_tokens = self._tokenize(candidate)
        ref_tokens = self._tokenize(reference)
        
        if not cand_tokens or not ref_tokens:
            return {'precision': 0.0, 'recall': 0.0, 'f1': 0.0}
        
        cand_ngrams = self._get_ngrams(cand_tokens, n)
        ref_ngrams = self._get_ngrams(ref_tokens, n)
        
        if not cand_ngrams or not ref_ngrams:
            return {'precision': 0.0, 'recall': 0.0, 'f1': 0.0}
        
        cand_counter = Counter(cand_ngrams)
        ref_counter = Counter(ref_ngrams)
        
        overlap = 0
        for ngram in cand_counter:
            if ngram in ref_counter:
                overlap += min(cand_counter[ngram], ref_counter[ngram])
        
        precision = overlap / len(cand_ngrams) if len(cand_ngrams) > 0 else 0.0
        recall = overlap / len(ref_ngrams) if len(ref_ngrams) > 0 else 0.0
        
        if precision + recall > 0:
            f1 = 2 * (precision * recall) / (precision + recall)
        else:
            f1 = 0.0
        
        return {'precision': round(precision, 4), 'recall': round(recall, 4), 'f1': round(f1, 4)}
    
    def rouge_1(self, candidate: str, reference: str) -> Dict[str, float]:
        """ROUGE-1 unigram score"""
        return self.rouge_n(candidate, reference, n=1)
    
    def rouge_2(self, candidate: str, reference: str) -> Dict[str, float]:
        """ROUGE-2 bigram score"""
        return self.rouge_n(candidate, reference, n=2)
    
    def rouge_l(self, candidate: str, reference: str) -> Dict[str, float]:
        """ROUGE-L longest common subsequence score"""
        cand_tokens = self._tokenize(candidate)
        ref_tokens = self._tokenize(reference)
        
        m, n = len(cand_tokens), len(ref_tokens)
        
        if m == 0 or n == 0:
            return {'precision': 0.0, 'recall': 0.0, 'f1': 0.0}
        
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if cand_tokens[i-1] == ref_tokens[j-1]:
                    dp[i][j] = dp[i-1][j-1] + 1
                else:
                    dp[i][j] = max(dp[i-1][j], dp[i][j-1])
        
        lcs = dp[m][n]
        
        precision = lcs / m
        recall = lcs / n
        
        if precision + recall > 0:
            f1 = 2 * (precision * recall) / (precision + recall)
        else:
            f1 = 0.0
        
        return {'precision': round(precision, 4), 'recall': round(recall, 4), 'f1': round(f1, 4)}
    
    def evaluate_all(self, candidate: str, reference: str) -> Dict[str, Dict[str, float]]:
        """Compute all ROUGE metrics"""
        return {
            'rouge-1': self.rouge_1(candidate, reference),
            'rouge-2': self.rouge_2(candidate, reference),
            'rouge-l': self.rouge_l(candidate, reference)
        }
    
    def get_detailed_report(self, candidate: str, reference: str) -> Dict:
        """Get detailed evaluation report with explanation"""
        scores = self.evaluate_all(candidate, reference)
        
        rouge1_score = scores['rouge-1']['f1']
        rouge2_score = scores['rouge-2']['f1']
        rougeL_score = scores['rouge-l']['f1']
        
        average_score = (rouge1_score + rouge2_score + rougeL_score) / 3
        
        if average_score >= 0.8:
            quality = "Excellent"
            feedback = "Summary is very similar to the reference. Great quality!"
        elif average_score >= 0.6:
            quality = "Good"
            feedback = "Summary captures most important information. Good quality."
        elif average_score >= 0.4:
            quality = "Average"
            feedback = "Summary captures some key points. Can be improved."
        else:
            quality = "Poor"
            feedback = "Summary needs improvement. Key information is missing."
        
        return {
            'rouge_1': scores['rouge-1'],
            'rouge_2': scores['rouge-2'],
            'rouge_l': scores['rouge-l'],
            'average_score': round(average_score, 4),
            'quality': quality,
            'feedback': feedback
        }