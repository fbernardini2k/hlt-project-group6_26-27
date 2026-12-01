"""Check of the generation limit (max_new_tokens 1024): are the cut answers loops or long regular answers?

Output:
  1. all 1364 test prompts, per model: answers cut at 1024 tokens, how many of them are verbatim loops (a larger limit
     would not end them) and how many are not (a larger limit could end them), loops in the ended answers, lengths
  2. the 250 evaluation prompts: reward model results without the cut answers, and mean reward of the cut answers
     (loops vs not loops)

Usage:
    python generation_limit_analysis.py
    python generation_limit_analysis.py --data "analysis&results_"
"""

import argparse
import json
import re
import statistics as st
from math import sqrt
from pathlib import Path

# Run number -> (reward file, generations file), relative to the data folder.
# Folder names are the teammates' (run 6 is "run06_" for the generations; run 10's generations are in the "run7_"
# folder of the drive).
FILES = {
    3: ("reward_models_/run3_/rewards_run3.json", "responses_/run3_/responses_run3.json"),
    7: ("reward_models_/run7_/rewards_run7.json", "responses_/run7_/responses_run7.json"),
    5: ("reward_models_/run5_/rewards_run5.json", "responses_/run5_/responses_run5.json"),
    6: ("reward_models_/run6_/rewards_run6.json", "responses_/run06_/responses_run06.json"),
    11: ("reward_models_/run11_/rewards_run11.json", "responses_/run11_/responses_run11.json"),
    10: ("reward_models_/run10_/rewards_run10.json", "responses_/run7_/responses_run10.json"),
    12: ("reward_models_/run12_/rewards_run12.json", "responses_/run12_/responses_run12.json"),
    15: ("reward_models_/run15_/rewards_run15.json", "responses_/run15_/responses_run15.json"),
    13: ("reward_models_/run13_/rewards_run13.json", "responses_/run13_/responses_run13.json"),
    16: ("reward_models_/run16_/rewards_run16.json", "responses_/run16_/responses_run16.json"),
    14: ("reward_models_/run14_/rewards_run14.json", "responses_/run14_/responses_run14.json"),
}
OLMO_RUNS = {13, 14, 15, 16}


def pearson(a, b):
    ma, mb = st.mean(a), st.mean(b)
    sa = sqrt(sum((x - ma) ** 2 for x in a))
    sb = sqrt(sum((y - mb) ** 2 for y in b))
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (sa * sb)


def is_true(value):
    """The generation files store the 'finished' flags as strings or booleans."""
    return value is True or str(value) == "True"


# ----------------------------------------------------------------- verbatim loop test
NUMBER = re.compile(r"\d{1,4}")


def is_loop(text):
    """True if the answer ends with the same block repeated word for word at least 3 times (30+ words in all). """
    words = text.split()
    
    if len(words) >= 2:
        words = [NUMBER.sub("#", w) for w in words[:-1]]
        n = len(words)
        
        for k in range(1, n // 3 + 1):
            block = words[n - k:]
            reps = 1
            
            while n - (reps + 1) * k >= 0 and words[n - (reps + 1) * k:n - reps * k] == block:
                reps += 1
            
            if reps >= 3 and reps * k >= 30:
                return True
    
    tail = text[:-1][-200:]
    
    if len(tail) == 200:
        for period in range(1, 51):
            if all(tail[i] == tail[i - period] for i in range(period, 200)):
                return True
    return False


# ----------------------------------------------------------------- sections
def generations_section(generations):
    print("\n=== 1. All 1364 test prompts (generations) ===")
    print("model              cut at 1024  verbatim loops  cut, not loop  ended, loop   median/mean chars  "
          "ended < 20 chars   base loops: ended / not a loop / new loops")
    
    printed_bases = set()
    
    for run, rows in generations.items():
        base = "OLMo base" if run in OLMO_RUNS else "Qwen base"
        
        if base not in printed_bases:
            printed_bases.add(base)
            print_generation_row(base, [r["response_before"] for r in rows], [r["finished_before"] for r in rows])
        
        base_loops = {r["prompt_id"] for r in rows if not is_true(r["finished_before"]) and is_loop(r["response_before"])}
        run_loops = {r["prompt_id"] for r in rows if not is_true(r["finished_after"]) and is_loop(r["response_after"])}
        base_loops_ended = sum(is_true(r["finished_after"]) for r in rows if r["prompt_id"] in base_loops)
        extra = f"{base_loops_ended} / {len(base_loops - run_loops)} / {len(run_loops - base_loops)}"
        
        print_generation_row(f"run {run}", [r["response_after"] for r in rows], [r["finished_after"] for r in rows], extra)


def print_generation_row(label, answers, finished, extra=""):
    cut = [a for a, f in zip(answers, finished) if not is_true(f)]
    loops = sum(is_loop(a) for a in cut)
    chars = [len(a) for a in answers]
    short = sum(len(a.strip()) < 20 for a, f in zip(answers, finished) if is_true(f))
    ended_loops = sum(is_loop(a) for a, f in zip(answers, finished) if is_true(f))
    lengths = f"{st.median(chars):.0f} / {st.mean(chars):.0f}"
    print(f"{label:<19}{len(cut):<13}{loops:<16}{len(cut) - loops:<15}{ended_loops:<14}{lengths:<19}{short:<19}{extra}")


def cut_answers_section(rewards):
    print("\n=== 2. Reward model, 250 prompts, without the answers cut at 1024 tokens (base or adapter) ===")
    
    for run, rows in rewards.items():
        kept = [r for r in rows if is_true(r["finished_before"]) and is_true(r["finished_after"])]
        
        if len(kept) == len(rows):
            continue
        
        d = [r["delta_reward"] for r in kept]
        dl = [r["delta_length"] for r in kept]
        cut = [r for r in rows if not is_true(r["finished_after"])]
        loops = [r["reward_after"] for r in cut if is_loop(r["response_after"])]
        regular = [r["reward_after"] for r in cut if not is_loop(r["response_after"])]
        mean = lambda x: f"{st.mean(x):+.2f}" if x else "-"
        
        print(f"run {run}: {len(kept)} prompts, mean dR {st.mean(d):+.2f}, median/mean dLen "
              f"{st.median(dl):+.1f} / {st.mean(dl):+.1f}, pearson {pearson(d, dl):+.2f}; "
              f"cut answers {len(cut)} (mean reward {mean([r['reward_after'] for r in cut])}): "
              f"{len(loops)} loops (mean reward {mean(loops)}), {len(regular)} not loops (mean reward {mean(regular)})")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    here = Path(__file__).resolve().parent
    parser.add_argument("--data", default=here / "analysis&results_", type=Path,
                        help="folder with reward_models_/ and responses_/")
    args = parser.parse_args()

    rewards = {run: json.loads((args.data / f[0]).read_text()) for run, f in FILES.items()}
    generations = {run: json.loads((args.data / f[1]).read_text()) for run, f in FILES.items()}

    generations_section(generations)
    cut_answers_section(rewards)


if __name__ == "__main__":
    main()
