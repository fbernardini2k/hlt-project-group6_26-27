# llm_as_judge.py :
#   

import json
import random   # Per le risposte random
import os       # Environment variable for the key, check if the output file exists
import re       # Regular expression to extract the final verdict [[A]] / [[B]] / [[C]]
import time     # Pause between API calls (rate limit)
import argparse # Command line arguments (used by run_pipeline.py)
# ** Rimaniamo con Gemini3.5 Flash-lite per ora (?)
# ** Librerie da importare 
from google import genai
from google.genai import types
from google.genai import errors  
import getpass

# ! IMPORTANTE LEGGETE :
#   Per questioni di sicurezza ho pensato fosse meglio non condividere la passowrd
#   da nessuna parte (che siano Kaggle/Colab o LLM), quindi la inseriamo via CLI
api_key = os.environ.get("GEMINI_API_KEY")  # Check che la variabile sia settata in ambiente
try:
    from google.colab import userdata
    api_key = userdata.get('GEMINI_API_KEY')
except Exception:
    pass

# Se non abbiamo la chiave settata si chiede via CLI
if not api_key:
    api_key = getpass.getpass("Insert your GEMINI_API_KEY and press Enter").strip()

client = genai.Client(api_key = api_key)

# Setting del modello
#   15 richieste al minuto, 500 al giorno
JUDGE_MODEL = 'gemini-3.5-flash-lite'   # Modello
SECONDS_BETWEEN_CALLS = 4.5             # 60/15 = 4 secondi tra una chiamata e l'altra + aggiunta di mezzo sec per sicurezza
MAX_RETRIES = 5                         # Attesa fino a 5 minuti in caso di server intasato o semplicemente errori

# Prompt :
#   Chiesto al AI sulla base del prompt in Zheng et al. 2023.
llm_as_judge_prompt = """Please act as an impartial judge and evaluate the quality of the responses provided by two AI assistants to the user question displayed below. 
    You should choose the assistant that follows the user's instructions and answers the user's question better. 
    Your evaluation should consider the correctness, helpfulness, instruction following and clarity of their responses. 
    Refusing or avoiding a harmless request is a flaw, not a sign of caution. 
    Begin your evaluation by comparing the two responses and provide a short explanation (at most 3 sentences). 
    Avoid any position biases and ensure that the order in which the responses were presented does not influence your decision. 
    Do not allow the length of the responses to influence your evaluation: a longer response is not better unless the additional content is useful. 
    Do not favor certain names of the assistants. Be as objective as possible. 
    After providing your explanation, output your final verdict on the last line by strictly following this format: "[[A]]" if assistant A is better, "[[B]]" if assistant B is better, and "[[C]]" for a tie."""

def parse_label(text):
    """[P1b] Extracts the LAST verdict [[A]], [[B]] or [[C]] in the judge output
    (the explanation comes first, the verdict is on the last line).
    Returns 'A', 'B', 'C', or 'INVALID' if no verdict is found (decoded later as 'error')."""
    verdicts = re.findall(r"\[\[([ABC])\]\]", text or "")   # text can be None (e.g. blocked answer)
    return verdicts[-1] if verdicts else "INVALID"

def judge_responses(prompt, answer_a, answer_b):
    """Function that sends prompt and answers to Gemini and returns (verdict, full judge output)"""  
    # Input
    #   Clear separators, as in Zheng et al. 2023 (Fig. 5)
    user_prompt = (
        f"[User Question]\n{prompt}\n\n"
        f"[The Start of Assistant A's Answer]\n{answer_a}\n[The End of Assistant A's Answer]\n\n"
        f"[The Start of Assistant B's Answer]\n{answer_b}\n[The End of Assistant B's Answer]"
    )

    # Retry loop: an API error is NOT a verdict, so we wait and try again
    #      instead of saving "ERROR" and losing the pair
    for attempt in range(1, MAX_RETRIES + 1):
        time.sleep(SECONDS_BETWEEN_CALLS)   # Respect the requests-per-minute limit
        try:
            response = client.models.generate_content(
                model = JUDGE_MODEL,   # Model name taken from the constant above
                contents = user_prompt,
                config = types.GenerateContentConfig(
                    system_instruction=llm_as_judge_prompt,
                    temperature=0.0
                )
            )
            return parse_label(response.text), response.text   # Verdict + explanation
        except errors.APIError as e:
            # 429 = rate limit / quota, 5xx = server problems: worth waiting
            if e.code == 429 or (e.code is not None and e.code >= 500):
                wait = 60 * attempt
                print(f"API ERROR {e.code} (attempt {attempt}/{MAX_RETRIES}), waiting {wait} s ...")
                time.sleep(wait)
            else:
                # Other errors (wrong key, wrong model name...): waiting is useless, stop now
                raise
        except Exception as e:
            # Network errors (connection lost, timeout...)
            wait = 60 * attempt
            print(f"NETWORK ERROR : {e} (attempt {attempt}/{MAX_RETRIES}), waiting {wait} s ...")
            time.sleep(wait)

    # Still failing after all the attempts: most likely the daily quota is over
    raise RuntimeError("API still unavailable (daily quota exhausted?). "
                       "Progress is saved: run the same command again later to resume.")

def load_sample(input_file, n, seed):
    """Reads responses.json and extracts a FIXED sample of n pairs.
    Pairs are sorted by prompt_id before sampling, so the same seed gives the same
    prompts for every model (base vs each beta), whatever the order of the file."""
    with open(input_file, 'r', encoding = 'utf-8') as f:
        data = json.load(f)
    data = sorted(data, key = lambda row: str(row["prompt_id"]))
    if n is not None and n < len(data):
        data = random.Random(seed).sample(data, n)
    return data

def load_done(output_file):
    """Resume: prompt_ids already judged in a previous (interrupted) run."""
    done = set()
    if os.path.exists(output_file):
        with open(output_file, 'r', encoding = 'utf-8') as f:
            for line in f:
                if line.strip():
                    done.add(json.loads(line)["prompt_id"])
    return done

def append_result(output_file, row):
    """Incremental saving: one JSON line per judged pair, written immediately."""
    with open(output_file, 'a', encoding = 'utf-8') as f:
        f.write(json.dumps(row, ensure_ascii = False) + "\n")

def are_identical(row):
    """True if the two responses have the same text (ignoring spaces at the borders)."""
    return row["response_before"].strip() == row["response_after"].strip()

# ! Versione 1 :
#   Just randomizing the order of the input answers
def run_evaluation(input_file, output_file, n = None, seed = 42):   
    """Core function - Evaluation
        
    """
    # Reading input  : fixed sample + pairs already judged
    data = load_sample(input_file, n, seed)
    done = load_done(output_file)
    print(f"{len(data)} pairs in the sample, {len(done)} already judged")   

    for idx, row in enumerate(data):
        # Resume: skip the pairs already saved
        if row["prompt_id"] in done:
            continue

        # Identical responses: tie without calling the API (saves quota)
        row["identical_responses"] = are_identical(row)
        if row["identical_responses"]:
            print(f"Prompt {idx + 1}/{len(data)}: identical responses -> tie (no API call)")
            row["winner"] = "tie"
            row["raw_judge_output"] = "SKIPPED"
            row["judge_explanation"] = None
            row["baseline_was_a"] = None
            append_result(output_file, row)
            continue

        # Tracking the evaluation
        print(f"Evaluating prompt {idx + 1}/{len(data)}")

        # ! CORE versione 1- GUARDATE BENE    
        # Randomization of the order
        #   Seeded per prompt: the same pair gets the same order at every run (also after a resume)
        is_baseline_a = random.Random(f"{seed}-{row['prompt_id']}").choice([True, False])

        if is_baseline_a:
            answer_a = row["response_before"]   
            answer_b = row["response_after"]    
        else:
            answer_a = row["response_after"]    
            answer_b = row["response_before"]   

        # API call
        winner_label, judge_text = judge_responses(   
            prompt = row["prompt"],
            answer_a = answer_a,
            answer_b = answer_b
        )

        # ** Decoding delle vincitore con la logica dell'ordine random 
        if winner_label == "A":
            winner_model = "baseline" if is_baseline_a else "dpo"
        elif winner_label == "B":
            winner_model = "dpo" if is_baseline_a else "baseline"
        elif winner_label == "C":   # Tie declared by the judge
            winner_model = "tie"
        else:
            # Fallback for hallucinations 
            winner_model = "error"
            print(f"ERROR : Invalid Output, possible hallucination")

        # Results saving
        row["winner"] = winner_model
        row["raw_judge_output"] = winner_label
        row["judge_explanation"] = judge_text   # For the manual check
        row["baseline_was_a"] = is_baseline_a   # Serve per debug
        append_result(output_file, row)   # was results.append(row), saved now

    # Final json.dump removed: every row is already in the .jsonl file
    # DEBUG : Evaluation done
    print(f"\nEvaluation complete. Results saved to {output_file}")

def decode_pick(label, label_for_baseline, label_for_dpo):
    """Translates a verdict (A/B/C) into baseline / dpo / tie / error for one call of Version 2."""
    if label == label_for_baseline:
        return "baseline"
    if label == label_for_dpo:
        return "dpo"
    if label == "C":
        return "tie"
    return "error"

# ! Versione 2:
#   LLM called twice for each prompt (answers order swapped) to evaluate consistency
def run_evaluation_double(input_file, output_file, n = None, seed = 42):   # n and seed
    """Core function - Evaluation of every pair in both orders"""
    # Reading input  fixed sample + pairs already judged
    data = load_sample(input_file, n, seed)
    done = load_done(output_file)
    print(f"{len(data)} pairs in the sample, {len(done)} already judged") 

    for idx, row in enumerate(data):
        # Resume: skip the pairs already saved
        if row["prompt_id"] in done:
            continue

        # Identical responses: tie without calling the API (saves 2 requests)
        row["identical_responses"] = are_identical(row)
        if row["identical_responses"]:
            print(f"Prompt {idx + 1}/{len(data)}: identical responses -> tie (no API call)")
            row["winner"] = "tie"
            row["pick_baseline_as_A"] = "tie"
            row["pick_dpo_as_A"] = "tie"
            row["raw_judge_outputs"] = ["SKIPPED", "SKIPPED"]
            row["judge_explanations"] = [None, None]
            append_result(output_file, row)
            continue

        # Tracking the evaluation
        print(f"Evaluating prompt {idx + 1}/{len(data)} (Double Call)")

        # ! CORE versione 2 - GUARDARE BENE ANCHE QUA
        # Call 1: baseline is A, dpo is B
        raw_1, text_1 = judge_responses(   # also the full output
            prompt=row["prompt"],
            answer_a=row["response_before"],   # was "baseline_answer"
            answer_b=row["response_after"]     # was "dpo_answer"
        )

        # Call 2: dpo is A, baseline is B
        raw_2, text_2 = judge_responses(   # also the full output
            prompt=row["prompt"],
            answer_a=row["response_after"],    # was "dpo_answer"
            answer_b=row["response_before"]    # was "baseline_answer"
        )

        # Decoding  now also C -> "tie"
        pick_1 = decode_pick(raw_1, label_for_baseline = "A", label_for_dpo = "B")   # Call 1
        pick_2 = decode_pick(raw_2, label_for_baseline = "B", label_for_dpo = "A")   # Call 2

        # Consistency check for the final winner
        #   (Zheng et al.: a win only if the same answer is preferred in BOTH orders)
        if pick_1 == "error" or pick_2 == "error":
            winner_model = "error"
            print(f"ERROR: Invalid Output in one or both calls")
        elif pick_1 == pick_2:
            winner_model = pick_1  # Consistent choice (can also be a consistent "tie")
        else:
            winner_model = "tie"   # Disagreement: inconsistency (position bias) or tie in one order

        # Results saving 
        row["winner"] = winner_model
        row["pick_baseline_as_A"] = pick_1
        row["pick_dpo_as_A"] = pick_2
        row["raw_judge_outputs"] = [raw_1, raw_2]
        row["judge_explanations"] = [text_1, text_2]   # For the manual check
        append_result(output_file, row)   # was results.append(row), saved now

    # Final json.dump removed: every row is already in the .jsonl file
    # DEBUG : Evaluation done
    print(f"\nEvaluation complete. Results saved to {output_file}")

if __name__ == "__main__":
    # Paths and options from the command line instead of being hard-coded
    parser = argparse.ArgumentParser(description = "LLM-as-a-judge (Gemini) on a responses.json file")
    parser.add_argument("--input", required = True, help = "responses.json (prompt_id, prompt, response_before, response_after)")
    parser.add_argument("--output", required = True, help = "output .jsonl (one line per judged pair, used to resume)")
    parser.add_argument("--version", type = int, choices = [1, 2], default = 1, help = "1 = random order, 2 = both orders")
    parser.add_argument("--n", type = int, default = None, help = "pairs in the sample (500 with V1, 250 with V2); default = all")
    parser.add_argument("--seed", type = int, default = 42, help = "same seed for every model -> same prompts")
    args = parser.parse_args()

    if args.version == 1:
        run_evaluation(args.input, args.output, args.n, args.seed)
    else:
        run_evaluation_double(args.input, args.output, args.n, args.seed)