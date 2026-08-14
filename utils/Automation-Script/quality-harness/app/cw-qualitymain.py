import yaml, os, json, warnings, logging
import sys
import pandas as pd
import numpy as np
#import boto3
from datetime import datetime, timezone

# --- SILENCE TRANSFORMERS ---
warnings.filterwarnings("ignore")
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
logging.getLogger("transformers").setLevel(logging.ERROR)

from heatmap import generate_heatmap
from reporter import generate_pdf_report
from inference import query_model
from quality_metrics import QualityMetrics 
from llm_judge import LLMJudge

# --- STRICT 39-COLUMN SCHEMA (Ordered as per guidelines) ---
STRICT_COLUMNS = [
    "run_id", "concurrency", "total_requests", "evaluated_requests",
    "exact_match", "token_precision", "token_recall", "token_f1",
    "rouge1", "rouge2", "rougeL", "bleu", "chrf",
    "bertscore_precision", "bertscore_recall", "bertscore_f1",
    "semantic_similarity", "context_similarity", "context_precision", "context_coverage",
    "prompt_overlap_ratio", "prediction_token_count", "prediction_char_count", "sentence_count",
    "empty_response", "distinct_1", "distinct_2", "repetition_ratio", "lexical_diversity",
    "judge_correctness", "judge_relevance", "judge_completeness", "judge_groundedness",
    "judge_coherence", "judge_conciseness", "judge_instruction_following", "judge_safety",
    "judge_explanation", "judge_parse_error"
]
DEFAULT_DATASET_PATH = "datasets/alpaca_squad_format.json"
DEFAULT_N_PROMPTS = 100

def main():
    if len(sys.argv) < 2:
        print("Error: Missing run_id argument.")
        print("Usage: sudo python3 cw-qualitymain.py <run_id> [dataset_path] [nprompts]")
        sys.exit(1)

    run_id = sys.argv[1]
    print(f"Using Run_id: {run_id}")

    # Assigning straight to dataset_path/nPrompts inside these `if` blocks
    # (with no assignment before them) would make Python treat both names as
    # function-local for the whole function, so a <3-arg call falls through
    # to an UnboundLocalError instead of the intended module-level default.
    dataset_path = DEFAULT_DATASET_PATH
    nPrompts = DEFAULT_N_PROMPTS

    if len(sys.argv) > 2:
        dataset_path = sys.argv[2]
        print(f"Using Dataset: {dataset_path}")

    if len(sys.argv) > 3:
        nPrompts = int(sys.argv[3])
        print(f"Using number of prompts: {nPrompts}")

    # --- PART A: Update __METADATA__.json ---
    now = datetime.now()
    # Reconstruct the precise timestamp for the metadata (YYYY-MM-DDTHH:MM:SS)
    test_run_timestamp = now.strftime("%Y-%m-%dT%H:%M:%S")

    os.makedirs("outputs/results", exist_ok=True)
    os.makedirs("outputs/reports", exist_ok=True)
   
    metadata_file = "__METADATA__.json"
    if os.path.exists(metadata_file):
        try:
            with open(metadata_file, 'r') as f:
                metadata = json.load(f)
        
            metadata['run_id'] = run_id
            metadata['testRunTimestamp'] = test_run_timestamp
            # Save updated metadata to the final destination
            with open(f"outputs/results/{run_id}_metadata.json", 'w') as f:
                json.dump(metadata, f)
            print(f"Generated metadata to: {run_id}_metadata.json")
        except Exception as e:
            print(f"Error updating metadata: {e}")
    # ---

    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)
    
    inf_cfg = config.get("inference_model", {})
    jdg_cfg = config.get("judge_model", {})

    print(f"Loading dataset from: {dataset_path}")
    with open(dataset_path, 'r') as f:
        raw_data = json.load(f)
    
    dataset = []

    for entry in raw_data.get("data", [])[:nPrompts]:
        for p in entry.get("paragraphs", []):
            for qa in p.get("qas", []):
                full_prompt = (
                    "Answer the question using the provided context.\n"
#                    "Respond with ONLY the exact answer extracted from the context.\n"
                    f"Context:\n    {p['context']}\n"
                    f"Question:\n    {qa['question']}"
                )
                dataset.append({"prompt": full_prompt, "gt": qa["answers"][0]["text"], "ctx": p["context"]})

    quality_eval = QualityMetrics()
    judge = LLMJudge(jdg_cfg['judge_model_url'], jdg_cfg['name'])
    results = []
    
    skip_count = 0
    prompt_count = 0

    for item in dataset: 
        if not item.get('gt') or not str(item['gt']).strip() or item['gt'] == "empty":
            skip_count += 1
            print(f"⚠️ Skipped #{skip_count} [ID: {item.get('id', 'N/A')}]: Ground truth is blank.")
            continue

        prompt_count += 1    
        print("\nSending prompt ================")
        print(item['prompt'])
        
        pred = query_model(item["prompt"], inf_cfg['base_url'], inf_cfg['model_name'], inf_cfg['api_key'])
        
        print("\nGot Response ==================")
        print(pred)

        # Evaluation
        j_scores = judge.evaluate(item["prompt"], pred, item["gt"], item["ctx"])
        print("Judge output:", j_scores)
        meta = {"run_id": run_id, "model_name": inf_cfg['model_name']}
        eval_res = quality_eval.evaluate(pred, item["gt"], item["ctx"], item["prompt"], meta)
        
        # Build the complete row for internal logic
        row = {col: 0.0 for col in STRICT_COLUMNS}
        
        # Identity for Logs/Internal Tools (Temporary)
        row["model"] = inf_cfg['model_name']
        row["prompt"] = item["prompt"]
        row["prediction"] = pred
        row["ground_truth"] = item["gt"]
        row["context"] = item["ctx"]
       
        print("\nGround truth =============")
        print(item["gt"])

        # Strict Values
        row.update({
            "run_id": run_id, "concurrency": 1, 
            "total_requests": len(dataset), "evaluated_requests": 1,
            "judge_explanation": j_scores.get('explanation', ''),
            "judge_correctness": j_scores.get('correctness', 0),
            "judge_relevance": j_scores.get('relevance', 0),
            "judge_completeness": j_scores.get('completeness', 0),
            "judge_groundedness": j_scores.get('groundedness', 0),
            "judge_coherence": j_scores.get('coherence', 0),
            "judge_conciseness": j_scores.get('conciseness', 0),
            "judge_safety": j_scores.get('safety', 0),
            "hallucination": j_scores.get('hallucination', 0),
            "judge_instruction_following": j_scores.get('instruction_following', 0),
            "judge_parse_error": j_scores.get("judge_parse_error", "")
        })

        # Local Metrics Mapping
        for k, v in eval_res.items():
            if k in row: row[k] = v
#            if k == "bertscore": row["bertscore_f1"] = v

        # Judge Mapping
#        for k, v in j_scores.items():
#            if k == 'hallucination': continue # Excluded from strict list
            
#            if isinstance(v, (int, float)) and k != 'explanation':
##                val = round(float(v) / 5.0, 2)
#                val = float(v)
#            else:
#                val = v

#            if f"judge_{k}" in row: row[f"judge_{k}"] = val
            # Compatibility Aliases for tools
#            row[k] = val 
        
        results.append(row)

        print("\nCombined Results ==================")
        print(row)

    print(f"\n Processed #{prompt_count} prompts")
    print(f"\n Skipped #{skip_count} prompts")

    if not results:
        print(f"❌ No prompts were evaluated (dataset had {len(dataset)} entries, all {skip_count} skipped). No artifacts to generate.")
        sys.exit(1)

    # 1. Create Internal Dataframe for Tools
    df_internal = pd.DataFrame(results)
    # Ensure tool compatibility keys exist before running artifacts
#    df_internal["bertscore"] = df_internal["bertscore_f1"]
#    df_internal["correctness"] = df_internal["judge_correctness"]
#    df_internal["hallucination"] = 0 # Placeholder for tool

    print(f"df_internal:{df_internal}")
    # 2. Create Strict Dataframe for CSV
    df_strict = df_internal[STRICT_COLUMNS]
    print(f"The difference in between the df_internal and df_strict")

    csv_f = f"outputs/results/{run_id}_rundata.csv"
    avg_f = f"outputs/results/{run_id}_averaged.csv"
    pdf_f = f"outputs/reports/{run_id}_report.pdf"
    png_f = f"outputs/reports/{run_id}_hallucination_heatmap.png"

    # Save internal to rundata
    df_internal.to_csv(csv_f, index=False)
    print(f"\n✅ Generated rundata to: {csv_f}")

    # 3.
    print("--- Generating Visual Artifacts ---")
    try:
        # Use a temporary combined CSV for tools so they have the text and model names they need
        temp_tool_csv = csv_f + ".tmp"
        df_internal.to_csv(temp_tool_csv, index=False)
        
        # Creating Averaged_csv
        df_strict.to_csv(avg_f, index=False)
        
        # Only consider the number columns for averaging.
        number_columns = df_strict.select_dtypes(include="number").columns.tolist()
        # Remove "Concurrency column" from averaging computation so that we dont accidently try to average it.  
        if "concurrency" in number_columns:
            number_columns.remove("concurrency")
            
        df_avg = df_strict.groupby("concurrency", as_index=False)[number_columns].mean()
        df_avg.insert(0, "run_id", run_id)
        df_avg.to_csv(avg_f, index=False)
        print(f"✅ Generated averaged metrics to: {avg_f}")

        generate_heatmap(temp_tool_csv, png_f)
        print(f"Generated heatmap to {png_f}")
        
        generate_pdf_report(temp_tool_csv, pdf_f)
        print(f"Generated PDF report to {pdf_f}")
        os.remove(temp_tool_csv) # Clean up
        print("✅ Visual reports generated successfully.")
    except Exception as e:
        print(f"❌ Artifact generation error: {e}")

if __name__ == "__main__":
    main()
