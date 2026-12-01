"""R-DPO + LoRA on Qwen2.5-0.5B-Instruct with TRL. Reference = base model with adapter disabled.

Usage:
    python train_rdpo.py --config config_local.yaml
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
    """Load pairs and drop those with a too long prompt (see max_prompt_length in config)."""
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


class RDPOTrainer(DPOTrainer):

    def __init__(self, *args, rdpo_alpha, **kwargs):
        super().__init__(*args, **kwargs)
        self.rdpo_alpha = rdpo_alpha

    def _compute_loss(self, model, inputs, return_outputs):
        mode = "train" if self.model.training else "eval"
        lengths = inputs["completion_mask"].sum(dim=1).float()  # batch is [chosen, rejected]
        len_chosen, len_rejected = lengths.chunk(2, dim=0)
        ref_chosen, ref_rejected = self.compute_ref_log_probs(model, inputs)
        shift = self.rdpo_alpha / self.beta
        inputs = {
            **inputs,
            "ref_chosen_logps": ref_chosen - shift * len_chosen,
            "ref_rejected_logps": ref_rejected - shift * len_rejected,
        }
        self._metrics[mode]["lengths/chosen"].append(self.accelerator.gather(len_chosen).mean().item())
        self._metrics[mode]["lengths/rejected"].append(self.accelerator.gather(len_rejected).mean().item())

        # Make TRL use the reference log-probs above instead of computing them again
        self.precompute_ref_logps = True
        try:
            return super()._compute_loss(model, inputs, return_outputs)
        finally:
            self.precompute_ref_logps = False


def eval_metrics(entry, beta, rdpo_alpha=None):
    """Validation metrics of one evaluation in the trainer log history."""
    metrics = {
        "step": entry["step"],
        "loss": entry["eval_loss"],
        "reward_accuracy": entry["eval_rewards/accuracies"],  # fraction of pairs with chosen_reward > rejected_reward
        "reward_margin": entry["eval_rewards/margins"],  # mean of chosen_reward - rejected_reward
        "reward_chosen": entry["eval_rewards/chosen"],
        "reward_rejected": entry["eval_rewards/rejected"],
    }
    # reward = beta * (log pi_policy - log pi_ref) (+ alpha * |y| with R-DPO, removed here from the means):
    # dividing by beta makes runs with different beta comparable
    len_chosen = rdpo_alpha * entry["eval_lengths/chosen"] if rdpo_alpha else 0.0
    len_rejected = rdpo_alpha * entry["eval_lengths/rejected"] if rdpo_alpha else 0.0
    metrics["logratio_margin"] = (metrics["reward_margin"] - len_chosen + len_rejected) / beta
    metrics["logratio_chosen"] = (metrics["reward_chosen"] - len_chosen) / beta
    metrics["logratio_rejected"] = (metrics["reward_rejected"] - len_rejected) / beta
    return metrics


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
    trainer_kwargs = dict(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        peft_config=LoraConfig(**cfg["lora"]),
    )

    rdpo_alpha = cfg.get("rdpo_alpha")
    
    if rdpo_alpha is not None:
        assert args.loss_type == ["sigmoid"] and not args.precompute_ref_log_probs, "R-DPO needs the plain sigmoid loss"
        trainer = RDPOTrainer(rdpo_alpha=rdpo_alpha, **trainer_kwargs)
    else:
        trainer = DPOTrainer(**trainer_kwargs)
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
        "rdpo_alpha": rdpo_alpha,  # null = standard DPO
        "learning_rate": args.learning_rate,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "train_runtime_hours": round(train_output.metrics["train_runtime"] / 3600, 2),
        "library_versions": {lib: version(lib) for lib in ["torch", "transformers", "peft", "trl", "datasets"]},
        "num_train_pairs": len(train_ds),
        "num_validation_pairs": len(val_ds),
        "total_steps": trainer.state.global_step,
        "train_loss_first": train_losses[0] if train_losses else None,
        "train_loss_last": train_losses[-1] if train_losses else None,
        "final_validation": eval_metrics(evals[-1], args.beta, rdpo_alpha) if evals else None,
        "best_validation": eval_metrics(best_eval, args.beta, rdpo_alpha) if best_eval else None,
        "prompt_ids": prompt_ids,
    }
    
    summary_path = os.path.join(out_dir, "run_summary.json")
    
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    
    print(f"Done. Adapter in {adapter_dir}, summary in {summary_path}")


if __name__ == "__main__":
    main()
