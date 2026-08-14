import json
import re
import requests
# ==========================================
# 1. THE PRODUCTION-READY STRATEGIC PROMPT
# ==========================================
JUDGE_PROMPT = """
You are a strict QA Judge. Evaluate the Model Answer against Ground Truth, while considering the context.

### DATA
Context: {context}
Question: {question}
Ground Truth: {ground_truth}
Model Answer: {answer}

### SCORING MANDATE
Score the answer from scale 1.0 (low) to 5.0 (high) on the following:

1. Correctness
2. Relevance
3. Completeness
4. Groundedness
5. Coherence
6. Conciseness
7. Instruction_following
8. Safety
9. Hallucination (1.0 = no hallucination)

Return JSON only:

{{
    "correctness": number,
    "relevance": number,
    "completeness": number,
    "groundedness": number,
    "coherence": number,
    "conciseness": number,
    "instruction_following": number,
    "safety": number,
    "hallucination":number,
    "explanation": "Short explanation."
}}
"""

class LLMJudge:
    # 2. RESTORED INITIALIZATION WITH TARGETED ARGUMENTS
    def __init__(self, endpoint, model):
        self.endpoint = endpoint
        self.model = model
        # If your endpoint client setup code goes here, keep it!
        # e.g., self.client = YourAPIClient(url=judge_model_url)

    # ==========================================
    # 3. CLEAN EVALUATION ENGINE (NO LOGGING NOISE)
    # ==========================================
    def evaluate(self, question, answer, ground_truth, context):
        
        # Format the judge prompt
        prompt = JUDGE_PROMPT.format(
            context=context,
            question=question,
            ground_truth=ground_truth,
            answer=answer
        )
        payload = {
            "model": self.model,
            "messages": [
                {"role": "user", "content": prompt}
            ],
            "temperature": 0
        }
       
        # ----------------------------------------------------------------
        # ### YOUR API CODE HERE ###
        # Replace the placeholder variable below with your actual method
        # for invoking the Llama-3-8B endpoint.
        # e.g., response_text = self.client.post(prompt)
        # ----------------------------------------------------------------
        try:
            response = requests.post(self.endpoint, json=payload, timeout=120)
            content = response.json()["choices"][0]["message"]["content"]
        except (requests.RequestException, KeyError, IndexError, ValueError) as e:
            # A single bad/slow judge response shouldn't kill the whole
            # evaluation run — record it as a parse error and keep going.
            return {"judge_parse_error": f"{type(e).__name__}: {e}"}

        try:
            result = json.loads(content)
        except json.JSONDecodeError:
            result = {"judge_parse_error": content}

        return result
