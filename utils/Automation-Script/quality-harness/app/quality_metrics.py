import numpy as np
import pandas as pd
import re
from evaluate import load
from bert_score import score as bert_score_fn
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
from datetime import datetime, timezone

class QualityMetrics:
    def __init__(self):
        print("--- Initializing Full Quality Metric Engine (39-Column Ready) ---")
        self.rouge = load("rouge")
        self.bleu = load("bleu")
        self.chrf = load("chrf")
        self.embed_model = SentenceTransformer('all-MiniLM-L6-v2')

    def _get_tokens(self, text):
        """Simple whitespace and punctuation cleaner for token-level metrics."""
        if not text: return []
        # Lowercase and remove non-alphanumeric for fair comparison
        return re.findall(r'\w+', text.lower())

    def evaluate(self, prediction, ground_truth, context, prompt, metadata):
        # --- 1. Basic NLP Metrics ---
        if not prediction or not ground_truth or not str(prediction).strip() or not str(ground_truth).strip():
            results_rouge = {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
            results_bleu = {"bleu": 0.0}
            results_chrf = {"score": 0.0}
        else:
            try:
                results_rouge = self.rouge.compute(predictions=[prediction], references=[ground_truth])
                results_bleu = self.bleu.compute(predictions=[prediction], references=[ground_truth])
                results_chrf = self.chrf.compute(predictions=[prediction], references=[ground_truth])
            except ZeroDivisionError:
                results_rouge = {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
                results_bleu = {"bleu": 0.0}
                results_chrf = {"score": 0.0}
        P, R, F1 = bert_score_fn([prediction], [ground_truth], lang="en", verbose=False)
        
        # --- 2. Token-Level Overlap (Fixes the 0.0 Token F1) ---
        p_tokens = self._get_tokens(prediction)
        gt_tokens = self._get_tokens(ground_truth)
        ctx_tokens = self._get_tokens(context)
        
        p_set, gt_set, ctx_set = set(p_tokens), set(gt_tokens), set(ctx_tokens)
        
        # Reference Overlap
        common_ref = p_set.intersection(gt_set)
        token_precision = len(common_ref) / len(p_set) if p_set else 0.0
        token_recall = len(common_ref) / len(gt_set) if gt_set else 0.0
        token_f1 = (2 * token_precision * token_recall) / (token_precision + token_recall) if (token_precision + token_recall) > 0 else 0.0

        # Context Overlap (Groundedness)
        common_ctx = p_set.intersection(ctx_set)
        context_precision = len(common_ctx) / len(p_set) if p_set else 0.0
        context_coverage = len(common_ctx) / len(ctx_set) if ctx_set else 0.0

        # --- 3. Semantic Similarity ---
        emb1 = self.embed_model.encode([prediction])
        emb2 = self.embed_model.encode([ground_truth])
        sem_sim = float(cosine_similarity(emb1, emb2)[0][0])

        # --- 4. Structural Metrics (Fixes the 0.0 Counts) ---
        char_count = len(prediction)
        word_count = len(p_tokens)
        sentence_count = len(re.split(r'[.!?]+', prediction)) if prediction else 0
        
        # Diversity (Distinct-n)
        distinct_1 = len(p_set) / word_count if word_count > 0 else 0.0
        
        # Context similarity
        ctx_emb = self.embed_model.encode([context])
        context_similarity = float(cosine_similarity(emb1, ctx_emb)[0][0])

        # Prompt overlap
        prompt_tokens = self._get_tokens(prompt)
        prompt_set = set(prompt_tokens)
        prompt_overlap_ratio = len(p_set.intersection(prompt_set)) / len(p_set) if p_set else 0.0

        # Distinct-2
        bigrams = list(zip(p_tokens, p_tokens[1:]))
        distinct_2 = len(set(bigrams)) / len(bigrams) if bigrams else 0.0

        # Repetition
        repetition_ratio = 1.0 - distinct_1

        # Lexical diversity
        lexical_diversity = len(p_set) / len(p_tokens) if p_tokens else 0.0

        # --- 5. Final Dictionary Output (39-Column Compatible) ---
        return {
            "run_id": metadata.get("run_id"),
            "timestamp": datetime.now(timezone.utc),
            "model": metadata.get("model_name"),
            "prompt": prompt,
            "prediction": prediction,
            "ground_truth": ground_truth,
            "context": context,
            
            # Reference Metrics
            "exact_match": 1 if prediction.strip().lower() == ground_truth.strip().lower() else 0,
            "token_precision": token_precision,
            "token_recall": token_recall,
            "token_f1": token_f1,
            "rouge1": results_rouge["rouge1"],
            "rouge2": results_rouge.get("rouge2", 0.0),
            "rougeL": results_rouge["rougeL"],
            "bleu": results_bleu["bleu"],
            "chrf": results_chrf["score"],
            "bertscore_f1": float(F1[0]),
            "bertscore_precision": float(P[0]),
            "bertscore_recall": float(R[0]),
            
            # Groundedness Metrics
            "semantic_similarity": sem_sim,
            "context_precision": context_precision,
            "context_coverage": context_coverage,
            "context_similarity": context_similarity,
            "prompt_overlap_ratio": prompt_overlap_ratio,
            "distinct_2": distinct_2,
            "repetition_ratio": repetition_ratio,
            "lexical_diversity": lexical_diversity,

            # Structural Metrics
            "prediction_token_count": float(word_count),
            "prediction_char_count": float(char_count),
            "sentence_count": float(sentence_count),
            "distinct_1": distinct_1,
            "empty_response": 1.0 if not prediction.strip() else 0.0,
            
            }
