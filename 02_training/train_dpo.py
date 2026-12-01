"""DPO + LoRA with TRL on the base model of the config (Qwen2.5-0.5B-Instruct; run 13: OLMo-2-0425-1B-SFT). Reference = base model with adapter disabled.

Usage:
    python train_dpo.py --config config_local.yaml
"""

import argparse
import json
import math
import os
import shutil
from importlib.metadata import version

import torch
import yaml
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from transformers.trainer_utils import get_last_checkpoint
from trl import DPOConfig, DPOTrainer


def load_pairs(source, split, num_pairs, seed, tokenizer, max_prompt_length):
    ds = load_dataset(source, split=split)

    if num_pairs:
        ds = ds.shuffle(seed=seed).select(range(min(num_pairs, len(ds))))

    def prompt_len(ex):
        text = tokenizer.apply_chat_template(ex["prompt"], tokenize=False, add_generation_prompt=True)
        return len(tokenizer(text, add_special_tokens=False)["input_ids"])

    n_before = len(ds)
    ds = ds.filter(lambda ex: prompt_len(ex) <= max_prompt_length)

    print(f"{split}: {len(ds)} pairs, dropped {n_before - len(ds)} with prompt > {max_prompt_length} tokens")
    return ds


def eval_metrics(entry, beta):
    """Validation metrics of one evaluation in the trainer log history."""
    return {
        "step": entry["step"],
        "loss": entry["eval_loss"],
        "reward_accuracy": entry["eval_rewards/accuracies"],  # fraction of pairs with chosen_reward > rejected_reward
        "reward_margin": entry["eval_rewards/margins"],  # mean of chosen_reward - rejected_reward
        "reward_chosen": entry["eval_rewards/chosen"],
        "reward_rejected": entry["eval_rewards/rejected"],
        # reward = beta * (log pi_policy - log pi_ref): dividing by beta makes runs with different beta comparable
        "logratio_margin": entry["eval_rewards/margins"] / beta,
        "logratio_chosen": entry["eval_rewards/chosen"] / beta,
        "logratio_rejected": entry["eval_rewards/rejected"] / beta,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    cli = parser.parse_args()

    with open(cli.config) as f:
        cfg = yaml.safe_load(f)

    seed = cfg["seed"]
    out_dir = cfg["output_dir"]
    data_cfg = cfg["data"]
    max_prompt_length = data_cfg["max_prompt_length"]

    os.makedirs(out_dir, exist_ok=True)
    set_seed(seed)

    shutil.copy(cli.config, os.path.join(out_dir, "config_used.yaml"))

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"])
    assert tokenizer.pad_token is not None, "tokenizer has no pad token"
    
    print(f"pad_token={tokenizer.pad_token!r} eos_token={tokenizer.eos_token!r}")
    
    ds = load_pairs(data_cfg["source"], data_cfg["split"], data_cfg.get("num_pairs"), seed, tokenizer, max_prompt_length)
    
    if data_cfg.get("val_split"):
        train_ds = ds
        val_ds = load_pairs(data_cfg["source"], data_cfg["val_split"], data_cfg.get("num_val_pairs"),seed, tokenizer, max_prompt_length)
    else:
        split = ds.train_test_split(test_size=data_cfg["val_fraction"], seed=seed)
        train_ds, val_ds = split["train"], split["test"]

    prompt_ids = {"train": list(train_ds["prompt_id"]), "validation": list(val_ds["prompt_id"])}

    train_ds = train_ds.select_columns(["prompt", "chosen", "rejected"])
    val_ds = val_ds.select_columns(["prompt", "chosen", "rejected"])

    model = AutoModelForCausalLM.from_pretrained(cfg["model_name"], dtype=cfg.get("model_dtype", "auto"))
    args = DPOConfig(
        output_dir=out_dir,
        seed=seed,
        report_to="none",
        **cfg["dpo"],
    )
    trainer = DPOTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        peft_config=LoraConfig(**cfg["lora"]),
    )
    trainer.model.print_trainable_parameters()

    # Resume
    checkpoint = get_last_checkpoint(out_dir)
    print(f"Resuming from {checkpoint}" if checkpoint else "Starting a new run")
    train_output = trainer.train(resume_from_checkpoint=checkpoint)
    adapter_dir = os.path.join(out_dir, "adapter")
    trainer.save_model(adapter_dir)

    history = trainer.state.log_history
    
    with open(os.path.join(out_dir, "metrics_history.json"), "w") as f:
        json.dump(history, f, indent=2)
    
    train_losses = [e["loss"] for e in history if "loss" in e]
    
    if any(math.isnan(x) for x in train_losses):
        print("WARNING: training loss became nan")

    evals = [e for e in history if "eval_loss" in e]
    best_step = trainer.state.best_global_step
    best_eval = next((e for e in evals if e["step"] == best_step), None)

    summary = {
        "base_model": cfg["model_name"],
        "adapter_path": os.path.abspath(adapter_dir),
        "adapter_from_step": best_step if args.load_best_model_at_end else trainer.state.global_step,
        "dataset": data_cfg["source"],
        "seed": seed,
        "beta": args.beta,
        "learning_rate": args.learning_rate,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "train_runtime_hours": round(train_output.metrics["train_runtime"] / 3600, 2),
        "library_versions": {lib: version(lib) for lib in ["torch", "transformers", "peft", "trl", "datasets"]},
        "num_train_pairs": len(train_ds),
        "num_validation_pairs": len(val_ds),
        "total_steps": trainer.state.global_step,
        "train_loss_first": train_losses[0] if train_losses else None,
        "train_loss_last": train_losses[-1] if train_losses else None,
        "final_validation": eval_metrics(evals[-1], args.beta) if evals else None,
        "best_validation": eval_metrics(best_eval, args.beta) if best_eval else None,  # by metric_for_best_model
        "prompt_ids": prompt_ids,
    }
    
    summary_path = os.path.join(out_dir, "run_summary.json")
    
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    
    print(f"Done. Adapter in {adapter_dir}, summary in {summary_path}")


if __name__ == "__main__":
    main()
