"""Recompute every number of the evaluation analysis

Sections of the output:
  1. reward model on the 250 prompts (per run, on the changed answers only, and without the answers cut at 1024 tokens)
  2. direct comparisons between runs on the same prompts
  3. LLM judge (verdicts, ties, position bias, longer-answer wins, agreement with the reward model)
  4. all 1364 test prompts: cut answers, verbatim loops, character lengths, very short answers
  5. format of the answers on the 250 prompts (list lines, paragraphs, headers, bold; simple regex counts)
  6. validation metrics of the training runs (run_summary.json)

Usage:
    python evaluation_analysis.py
    python evaluation_analysis.py --data "analysis&results_" --results results
"""

import argparse
import json
import random
import re
import statistics as st
from math import comb, sqrt
from pathlib import Path


FILES = {
    3: ("reward_models_/run3_/rewards_run3.json", "llm_as_a_judge_/run3_/judged_run3_v2.jsonl", "responses_/run3_/responses_run3.json"),
    7: ("reward_models_/run7_/rewards_run7.json", "llm_as_a_judge_/run7_/judged_run7_v2.jsonl", "responses_/run7_/responses_run7.json"),
    5: ("reward_models_/run5_/rewards_run5.json", "llm_as_a_judge_/run5_/judged_run5_v2.jsonl", "responses_/run5_/responses_run5.json"),
    6: ("reward_models_/run6_/rewards_run6.json", "llm_as_a_judge_/run6_/judged_run06_v2.jsonl", "responses_/run06_/responses_run06.json"),
    11: ("reward_models_/run11_/rewards_run11.json", "llm_as_a_judge_/run11_/judged_run11_v2.jsonl", "responses_/run11_/responses_run11.json"),
    10: ("reward_models_/run10_/rewards_run10.json", "llm_as_a_judge_/run10_/judged_run10_v2.jsonl", "responses_/run7_/responses_run10.json"),
    12: ("reward_models_/run12_/rewards_run12.json", "llm_as_a_judge_/run12_/judged_run12_v2.jsonl", "responses_/run12_/responses_run12.json"),
    15: ("reward_models_/run15_/rewards_run15.json", "llm_as_a_judge_/run15_/judged_run15_std_v2.jsonl", "responses_/run15_/responses_run15.json"),
    13: ("reward_models_/run13_/rewards_run13.json", "llm_as_a_judge_/run13_/judged_run13_v2.jsonl", "responses_/run13_/responses_run13.json"),
    16: ("reward_models_/run16_/rewards_run16.json", "llm_as_a_judge_/run16_/judged_run16_v2.jsonl", "responses_/run16_/responses_run16.json"),
    14: ("reward_models_/run14_/rewards_run14.json", "llm_as_a_judge_/run14_/judged_run14_v2.jsonl", "responses_/run14_/responses_run14.json"),
}
OLMO_RUNS = {13, 14, 15, 16}
NAMES = {3: "DPO b0.1", 7: "DPO b0.1 seed43", 5: "DPO b0.05", 6: "DPO b0.5", 11: "DPO random", 10: "R-DPO",
         12: "R-DPO random", 15: "OLMo b0.05", 13: "OLMo b0.1", 16: "OLMo b0.5", 14: "OLMo LR8e-5"}

# Direct comparisons on the same prompts: (first run, second run) -> reward of the first - reward of the second
DIRECT = [(7, 3), (10, 3), (12, 11), (12, 3), (11, 3)]
BOOTSTRAP_SAMPLES = 5000
BOOTSTRAP_SEED = 0


# ----------------------------------------------------------------- statistics
def sign_test(wins, losses):
    """Two-sided exact sign test (ties already excluded)."""
    n, k = wins + losses, min(wins, losses)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def bootstrap_ci(values):
    """95% percentile bootstrap interval of the mean."""
    rng = random.Random(BOOTSTRAP_SEED)
    means = sorted(sum(rng.choice(values) for _ in values) / len(values) for _ in range(BOOTSTRAP_SAMPLES))
    return means[int(0.025 * BOOTSTRAP_SAMPLES)], means[int(0.975 * BOOTSTRAP_SAMPLES) - 1]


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
    """True if the answer ends with the same block repeated word for word at least 3 times (30+ words in all).

    The last word is ignored (it can be cut mid-word by the token limit) and numbers up to 4 digits are treated as
    equal. For text without spaces: the last 200 characters made of one block of at most 50 characters repeated exactly.
    """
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
def reward_section(rewards):
    print("\n=== 1. Reward model, 250 prompts (delta = adapter - base) ===")
    print("run  name             mean dR [95% CI]        higher/lower/equal (p)   median/mean dLen  longer/shorter (p)"
          "   identical  cut base/adapter  pearson")
    for run, rows in rewards.items():
        d = [r["delta_reward"] for r in rows]
        dl = [r["delta_length"] for r in rows]
        hi, lo = sum(x > 0 for x in d), sum(x < 0 for x in d)
        
        longer, shorter = sum(x > 0 for x in dl), sum(x < 0 for x in dl)
        lo_ci, hi_ci = bootstrap_ci(d)
        identical = sum(r["response_before"] == r["response_after"] for r in rows)
        cut_base = sum(not is_true(r["finished_before"]) for r in rows)
        cut_after = sum(not is_true(r["finished_after"]) for r in rows)

        print(f"{run:<4} {NAMES[run]:<16} {st.mean(d):+.2f} [{lo_ci:+.2f}, {hi_ci:+.2f}]   "
              f"{hi}/{lo}/{len(d) - hi - lo} ({sign_test(hi, lo):.2g})".ljust(72)
              + f"{st.median(dl):+.1f} / {st.mean(dl):+.1f}".ljust(18)
              + f"{longer}/{shorter} ({sign_test(longer, shorter):.2g})".ljust(21)
              + f"{identical:<11}{cut_base}/{cut_after}".ljust(29) + f"{pearson(d, dl):+.2f}")
    print("\nMean / median answer length (Qwen2.5 tokens), base and adapter:")
    
    for run, rows in rewards.items():
        before = [r["length_before"] for r in rows]
        after = [r["length_after"] for r in rows]
        print(f"run {run}: base {st.mean(before):.1f} / {st.median(before):.1f}, adapter {st.mean(after):.1f} / "
              f"{st.median(after):.1f} (mean change {100 * (st.mean(after) / st.mean(before) - 1):+.1f}%)")
    # OLMo leaves many answers identical to the base, so its median dLen over all prompts is 0 for every beta
    
    print("\nMedian dLen on the answers that differ from the base only (slide on OLMo, 2026-11-21):")
    for run, rows in rewards.items():
        changed = [r["delta_length"] for r in rows if r["response_before"] != r["response_after"]]
        print(f"run {run}: {len(changed)} changed answers, median dLen {st.median(changed):+.1f}")
    
    print("\nWithout the answers cut at 1024 tokens (base or adapter):")
    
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


def direct_section(rewards):
    print("\n=== 2. Direct comparisons on the same prompts (reward of first - reward of second) ===")
    
    for a, b in DIRECT:
        ra = {r["prompt_id"]: r for r in rewards[a]}
        rb = {r["prompt_id"]: r for r in rewards[b]}
        d = [ra[p]["reward_after"] - rb[p]["reward_after"] for p in ra]
        dl = [ra[p]["length_after"] - rb[p]["length_after"] for p in ra]
        hi, lo = sum(x > 0 for x in d), sum(x < 0 for x in d)
        lo_ci, hi_ci = bootstrap_ci(d)
        print(f"run {a} - run {b}: {st.mean(d):+.3f} [{lo_ci:+.2f}, {hi_ci:+.2f}], {hi} higher / {lo} lower "
              f"(p {sign_test(hi, lo):.2g}), median/mean dLen {st.median(dl):+.1f} / {st.mean(dl):+.1f}")
    
    r11 = {r["prompt_id"]: r for r in rewards[11]}
    r3 = {r["prompt_id"]: r for r in rewards[3]}
    
    much_longer = [p for p in r11 if is_true(r11[p]["finished_after"]) and is_true(r3[p]["finished_after"])
                   and r11[p]["length_after"] - r3[p]["length_after"] > 100]
    run3_wins = sum(r3[p]["reward_after"] > r11[p]["reward_after"] for p in much_longer)
    print(f"Run 11 more than 100 tokens longer than run 3 (both ending): {len(much_longer)} prompts, "
          f"run 3 higher reward in {run3_wins}")


def judge_section(rewards, judged):
    print("\n=== 3. LLM judge (win only if both orders agree) ===")
    print("run  W/L/T (err)        win rate  decisive (p)     ties: total/identical/orders disagree/tie in both"
          "   position A/B in both orders   longer wins   agrees with RM")
    
    for run, rows in judged.items():
        w = sum(j["winner"] == "dpo" for j in rows)
        l = sum(j["winner"] == "baseline" for j in rows)
        t = sum(j["winner"] == "tie" for j in rows)
        ties = [j for j in rows if j["winner"] == "tie"]
        identical = sum(j["identical_responses"] for j in ties)
        tie_both = sum(not j["identical_responses"] and j["pick_baseline_as_A"] == "tie" and j["pick_dpo_as_A"] == "tie"
                       for j in ties)
        # Position A in both orders
        pos_a = sum(j["pick_baseline_as_A"] == "baseline" and j["pick_dpo_as_A"] == "dpo" for j in rows)
        pos_b = sum(j["pick_baseline_as_A"] == "dpo" and j["pick_dpo_as_A"] == "baseline" for j in rows)
        
        # Longer answer wins: 
        decisive = [j for j in rows if j["winner"] in ("dpo", "baseline")
                    and len(j["response_after"]) != len(j["response_before"])]
        longer_wins = sum((len(j["response_after"]) > len(j["response_before"])) == (j["winner"] == "dpo")
                          for j in decisive) / len(decisive)
        
        # Agreement
        delta = {r["prompt_id"]: r["delta_reward"] for r in rewards[run]}
        pairs = [(delta[j["prompt_id"]] > 0) == (j["winner"] == "dpo") for j in rows
                 if j["winner"] in ("dpo", "baseline") and delta[j["prompt_id"]] != 0]
        print(f"{run:<4} {w}/{l}/{t} ({len(rows) - w - l - t})".ljust(24)
              + f"{(w + t / 2) / (w + l + t):.3f}     {w / (w + l):.1%} ({sign_test(w, l):.2g})".ljust(27)
              + f"{t} ({t / len(rows):.0%}) / {identical} / {t - identical - tie_both} / {tie_both}".ljust(43)
              + f"{pos_a} / {pos_b} ({pos_a / len(rows):.1%} of pairs)".ljust(30)
              + f"{longer_wins:.0%}".ljust(14) + f"{sum(pairs) / len(pairs):.0%}")


def generations_section(generations):
    print("\n=== 4. All 1364 test prompts (generations) ===")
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


def format_section(rewards):
    print("\n=== 5. Format of the answers, 250 prompts (mean per answer) ===")
    print("model              list lines  paragraphs  headers  bold")

    def counts(text):
        lines = text.split("\n")
        return (sum(bool(re.match(r"\s*([-*•]|\d+[.)])\s", x)) for x in lines),
                len([p for p in re.split(r"\n\s*\n", text) if p.strip()]),
                sum(x.lstrip().startswith("#") for x in lines),
                len(re.findall(r"\*\*[^*]+\*\*", text)))

    def row(label, texts):
        c = [counts(t) for t in texts]
        print(f"{label:<19}" + "".join(f"{st.mean(x[i] for x in c):<12.1f}" for i in range(4)))

    row("Qwen base", [r["response_before"] for r in rewards[3]])
    
    for run in (6, 3, 5, 11, 10, 12):
        row(f"run {run}", [r["response_after"] for r in rewards[run]])


def validation_section(results_dir):
    print("\n=== 6. Validation metrics of the saved adapter (best checkpoint) and of the last step ===")
    print("run                          step  accuracy  log-ratio chosen  log-ratio margin   (last step: margin)")
    
    paths = list(results_dir.glob("*/full_run/run_summary.json")) + list(results_dir.glob("*/run_summary.json"))
    
    for path in sorted(paths, key=lambda x: x.parts[-3] if x.parent.name == "full_run" else x.parts[-2]):
        summary = json.loads(path.read_text())
        
        best, last = summary["best_validation"], summary["final_validation"]
        chosen = best.get("logratio_chosen", best["reward_chosen"] / 0.1)
        
        margin = best.get("logratio_margin", best["reward_margin"] / 0.1)
        last_margin = last.get("logratio_margin", last["reward_margin"] / 0.1)
        
        name = path.parts[-3] if path.parent.name == "full_run" else path.parts[-2]
        
        print(f"{name:<29}{best['step']:<6}{best['reward_accuracy']:<10.3f}{chosen:<18.2f}{margin:<19.2f}"
              f"{last_margin:.2f}")
    
    print("\nTraining health (metrics_history.json): train loss first / last / mean, max gradient norm, any nan, "
          "largest rise of the validation loss between two evaluations")
    
    histories = list(results_dir.glob("*/full_run/metrics_history.json")) + list(results_dir.glob("*/metrics_history.json"))
    
    for path in sorted(histories, key=lambda x: x.parts[-3] if x.parent.name == "full_run" else x.parts[-2]):
        name = path.parts[-3] if path.parent.name == "full_run" else path.parts[-2]
        history = json.loads(path.read_text())
        history = history.get("log_history", history) if isinstance(history, dict) else history
        loss = [h["loss"] for h in history if "loss" in h]
        grad = [h["grad_norm"] for h in history if "grad_norm" in h]
        eval_loss = [h["eval_loss"] for h in history if "eval_loss" in h]
        rise = max([b - a for a, b in zip(eval_loss, eval_loss[1:])] + [0.0])
        has_nan = any(x != x for x in loss + grad + eval_loss)
        
        print(f"{name:<29}{loss[0]:.3f} / {loss[-1]:.3f} / {st.mean(loss):.3f}   grad max {max(grad):<7.1f}"
              f"nan {has_nan}   eval_loss rise {rise:+.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    here = Path(__file__).resolve().parent
    parser.add_argument("--data", default=here / "analysis&results_", type=Path,
                        help="folder with reward_models_/, llm_as_a_judge_/, responses_/")
    parser.add_argument("--results", default=here / "results", type=Path, help="folder with our training runs")
    args = parser.parse_args()

    rewards = {run: json.loads((args.data / f[0]).read_text()) for run, f in FILES.items()}
    judged = {run: [json.loads(line) for line in (args.data / f[1]).read_text().splitlines() if line.strip()]
              for run, f in FILES.items()}
    generations = {run: json.loads((args.data / f[2]).read_text()) for run, f in FILES.items()}

    reward_section(rewards)
    direct_section(rewards)
    judge_section(rewards, judged)
    generations_section(generations)
    format_section(rewards)
    validation_section(args.results)


if __name__ == "__main__":
    main()
