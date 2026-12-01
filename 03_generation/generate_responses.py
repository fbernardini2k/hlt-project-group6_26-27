# generate_responses.py :
# Genera le risposte del modello base prima del training e del modello con adapter DPOsui prompt del test.
# 
# Decodifica greedy
# Produce in output un file responses.json
#
# ! Prova locale che ho eseguito :
# python generate_responses.py --adapter <cartella_adapter> --output responses_try.json --limit 8 --batch-size 4

# imports
import argparse
import json
import time
from importlib.metadata import version

import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

# Generatore di risposte
def generate_all(model, tokenizer, texts, max_new_tokens, batch_size, eos_ids, label):
    """Genera una risposta per ogni testo (già con chat template).
    Restituisce (risposte, finite) nello stesso ordine di `texts`."""
    # Lunghezza in token di ogni prompt
    lengths = [len(tokenizer(t, add_special_tokens=False)["input_ids"]) for t in texts]
    # Ordine dal prompt più lungo al più corto: meno padding nei batch e, se la memoria non basta, l'errore esce subito
    order = sorted(range(len(texts)), key=lambda i: -lengths[i])

    answers = [None] * len(texts)    # le risposte, rimesse poi nell'ordine originale
    finished = [None] * len(texts)   # True se la risposta è finita da sola, False se tagliata dal limite
    start = time.time()

    for b in range(0, len(order), batch_size):
        idx = order[b:b + batch_size]                 # posizioni dei prompt di questo batch
        batch = [texts[i] for i in idx]
        # Trasformo i testi in token; il padding (a sinistra) porta il batch alla stessa lunghezza
        inputs = tokenizer(batch, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)

        with torch.inference_mode():                  # niente gradienti: più veloce e meno memoria
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,        # ! tetto di lunghezza (1024) - GUARDATE PRIMA FILE max_new_token.ipynb
                do_sample=False,                      # GREEDY: sempre il token più probabile - RIPRODUCIBILITà
                temperature=None, top_p=None, top_k=None,  # tolgo le impostazioni di campionamento di Qwen
                repetition_penalty=1.0,               # nessuna penalità: il default di Qwen la attiva
                pad_token_id=tokenizer.pad_token_id,
            )

        # Tengo solo i token nuovi, togliendo il prompt
        new_tokens = out[:, inputs["input_ids"].shape[1]:]
        decoded = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
        for j, i in enumerate(idx):
            answers[i] = decoded[j].strip()
            # Finita da sola = ha generato un token di fine turno prima del limite
            finished[i] = any(t in eos_ids for t in new_tokens[j].tolist())

        done = min(b + batch_size, len(order))
        print(f"[{label}] {done}/{len(order)} prompt | {time.time() - start:.0f}s")

    return answers, finished

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", required=True)                 # cartella dell'adapter DPO
    parser.add_argument("--output", required=True)                  # file responses.json da scrivere
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--dataset", default="FeldMare/ultrafeedback-length-balanced-qwen2.5-0.5b")
    parser.add_argument("--split", default="test")
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int, default=None)          # solo i primi N prompt, se volete fare un test
    parser.add_argument("--dtype", default="float32")               # come nel training
    parser.add_argument("--reuse-before", default=None)             # responses.json da cui copiare il "prima"
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Carico il test; con --limit prendo solo i primi N prompt, sempre gli stessi
    ds = load_dataset(args.dataset, split=args.split)
    if args.limit:
        ds = ds.select(range(min(args.limit, len(ds))))
    print(f"{len(ds)} prompt, device={device}")

    # Tokenizer con padding a sinistra (serve ai modelli che generano a destra)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    tokenizer.padding_side = "left"
    # Token di fine turno di Qwen: <|im_end|> e <|endoftext|>
    eos_ids = {tokenizer.convert_tokens_to_ids("<|im_end|>"), tokenizer.convert_tokens_to_ids("<|endoftext|>")}
    eos_ids.add(tokenizer.eos_token_id)

    # Modello base + adapter LoRA
    model = AutoModelForCausalLM.from_pretrained(args.base_model, dtype=getattr(torch, args.dtype)).to(device)
    model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()                                                    # modalità generazione

    # Prompt con il chat template, come in train_dpo.py
    texts = [tokenizer.apply_chat_template(ex["prompt"], tokenize=False, add_generation_prompt=True) for ex in ds]
    n_multi = sum(len(ex["prompt"]) > 1 for ex in ds)
    if n_multi:
        print(f"ATTENZIONE: {n_multi} prompt hanno più di un messaggio, nel file salvo solo l'ultimo")

    # "PRIMA": adapter spento = modello originale (e riferimento del DPO)
    if args.reuse_before:
        with open(args.reuse_before, encoding="utf-8") as f:
            prev = {r["prompt_id"]: r for r in json.load(f)}
        before = [prev[pid]["response_before"] for pid in ds["prompt_id"]]
        finished_before = [prev[pid]["finished_before"] for pid in ds["prompt_id"]]
        print("Risposte 'prima' copiate da", args.reuse_before)
    else:
        with model.disable_adapter():
            before, finished_before = generate_all(model, tokenizer, texts, args.max_new_tokens,
                                                   args.batch_size, eos_ids, "prima")

    # "DOPO": adapter acceso
    after, finished_after = generate_all(model, tokenizer, texts, args.max_new_tokens,
                                         args.batch_size, eos_ids, "dopo")

    # Costruisco il responses.json (stesso schema per P1, P3, P4)
    rows = []
    for k, ex in enumerate(ds):
        rows.append({
            "prompt_id": ex["prompt_id"],
            "prompt": ex["prompt"][-1]["content"],        # il testo della domanda
            "response_before": before[k],
            "response_after": after[k],
            "finished_before": finished_before[k],
            "finished_after": finished_after[k],
        })
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    # File con le impostazioni usate, per riprodurre il run
    meta = {
        "base_model": args.base_model, "adapter": args.adapter, "dataset": args.dataset,
        "split": args.split, "num_prompts": len(ds), "max_new_tokens": args.max_new_tokens,
        "dtype": args.dtype, "greedy": True, "seed": args.seed,
        "library_versions": {lib: version(lib) for lib in ["torch", "transformers", "peft", "datasets"]},
    }
    with open(args.output + ".meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    # Riepilogo: quante risposte sono state tagliate dal limite
    n = len(rows)
    print(f"Fatto: {n} coppie in {args.output}")
    print(f"Tagliate dal limite -> prima: {n - sum(finished_before)}, dopo: {n - sum(finished_after)}")


if __name__ == "__main__":
    main()