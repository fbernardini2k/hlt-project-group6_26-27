"""Dall'UltraFeedback originale al dataset DPO: tutto in questo file.

Esecuzione dalla radice del progetto:
    uv run --project dataset-creation python dataset-creation/create_dataset.py

Risultato: 5.000 train, 500 validation e 1.364 test, con 50/50 in ogni bin.
I plot si generano separatamente con plot_dataset.py. Nessun upload remoto.
"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.feature_extraction.text import TfidfVectorizer
from sparse_dot_topn import sp_matmul_topn
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent
SOURCE = "HuggingFaceH4/ultrafeedback_binarized"
SOURCE_REVISION = "3949bf5f8c17c394422ccfab0c31ea9c20bdeb85"
TOKENIZER = "Qwen/Qwen2.5-0.5B"
TOKENIZER_REVISION = "060db6499f32faf8b98477b0a26969ef7d8b9987"
SEED = 42
PARENT_SIZES = {"train": 10000, "validation": 1000}
TEXT_ROLES = {"prompt": "user", "chosen": "assistant", "rejected": "assistant"}
EXPORT_COLUMNS = [
    "prompt_id",
    "pair_id",
    "prompt",
    "chosen",
    "rejected",
    "score_chosen",
    "score_rejected",
]


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False))


def normalize(text):
    """Normalizza solo per confrontare duplicati; i testi esportati restano originali."""
    return " ".join(text.split())


def sha256(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# 1. Leggere e pulire la fonte --------------------------------------------------


def source_file(split, cache):
    """Scarica soltanto il Parquet richiesto, alla revisione fissata sopra."""
    return Path(
        hf_hub_download(
            SOURCE,
            f"data/{split}-00000-of-00001.parquet",
            repo_type="dataset",
            revision=SOURCE_REVISION,
            cache_dir=str(cache / "hf"),
        )
    )


def clean_source(path, split):
    """Estrae prompt/risposte e registra un solo motivo di esclusione per riga."""
    columns = ["prompt", "prompt_id", "chosen", "rejected", "score_chosen", "score_rejected"]
    examples = pq.read_table(path, columns=columns).to_pylist()
    rows, exclusions = [], {}
    for index, example in enumerate(examples):
        chosen, rejected = example["chosen"], example["rejected"]
        reason = None
        if (
            len(chosen) != 2
            or len(rejected) != 2
            or chosen[0]["role"] != "user"
            or rejected[0]["role"] != "user"
            or chosen[1]["role"] != "assistant"
            or rejected[1]["role"] != "assistant"
            or chosen[0]["content"] != rejected[0]["content"]
            or chosen[0]["content"] != example["prompt"]
        ):
            reason = "malformed_context"
        elif not all(
            normalize(text)
            for text in [example["prompt"], chosen[1]["content"], rejected[1]["content"]]
        ):
            reason = "empty"
        elif normalize(chosen[1]["content"]) == normalize(rejected[1]["content"]):
            reason = "identical_responses"
        elif not (
            np.isfinite(example["score_chosen"])
            and np.isfinite(example["score_rejected"])
            and example["score_chosen"] > example["score_rejected"]
        ):
            reason = "invalid_or_nonpositive_score_margin"
        if reason:
            exclusions[reason] = exclusions.get(reason, 0) + 1
            continue
        rows.append(
            {
                "source_split": split,
                "source_index": index,
                "prompt_id": example["prompt_id"],
                "prompt": example["prompt"],
                "chosen": chosen[1]["content"],
                "rejected": rejected[1]["content"],
                "score_chosen": example["score_chosen"],
                "score_rejected": example["score_rejected"],
                "prompt_hash": sha256(normalize(example["prompt"])),
            }
        )
    return pd.DataFrame(rows), {"raw": len(examples), "exclusions": exclusions}


# 2. Misurare le lunghezze -----------------------------------------------------


def measure_lengths(pairs, tokenizer, max_tokens):
    """lp/lc/lr: testo puro. tc/tr: intera conversazione con il chat template."""
    pairs = pairs.copy()
    for text_column, length_column in [
        ("prompt", "lp"),
        ("chosen", "lc"),
        ("rejected", "lr"),
        ("chosen", "tc"),
        ("rejected", "tr"),
    ]:
        print(f"Conteggio token: {length_column}", flush=True)
        lengths = []
        for start in range(0, len(pairs), 512):
            batch = pairs.iloc[start : start + 512]
            if length_column in ["tc", "tr"]:
                conversations = [
                    [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]
                    for prompt, answer in zip(batch.prompt, batch[text_column])
                ]
                encoded = tokenizer.apply_chat_template(
                    conversations,
                    tokenize=True,
                    add_generation_prompt=False,
                )
            else:
                encoded = tokenizer(
                    batch[text_column].tolist(), add_special_tokens=False, verbose=False
                )["input_ids"]
            lengths.extend(len(tokens) for tokens in encoded)
        pairs[length_column] = lengths
    pairs["delta"] = pairs.lc - pairs.lr
    pairs["mean_length"] = (pairs.lc + pairs.lr) / 2
    pairs["relative_gap"] = abs(pairs.delta) / (pairs.lc + pairs.lr)
    pairs["margin"] = pairs.score_chosen - pairs.score_rejected
    pairs["chosen_longer"] = pairs.delta > 0
    pairs["within_context"] = (pairs.tc <= max_tokens) & (pairs.tr <= max_tokens)
    return pairs


def load_features(cache, max_tokens):
    """La cache evita di ripetere la tokenizzazione, non richiede dataset già ridotti."""
    signature = {"dataset_revision": SOURCE_REVISION, "tokenizer_revision": TOKENIZER_REVISION}
    signature_path = cache / "source_signature.json"
    if signature_path.exists() and json.loads(signature_path.read_text()) != signature:
        raise ValueError("Revisioni diverse: usare una nuova cartella --cache-dir.")
    if (cache / "features.parquet").exists():
        pairs = pd.read_parquet(cache / "features.parquet")
        audit = json.loads((cache / "audit.json").read_text())
    else:
        tables, audit = [], {}
        for split in ["train_prefs", "test_prefs"]:
            pairs, audit[split] = clean_source(source_file(split, cache), split)
            # Questi file permettono una verifica indipendente degli export.
            pairs.to_parquet(cache / f"validated_{split}.parquet", index=False)
            write_json(cache / f"validated_{split}.json", audit[split])
            tables.append(pairs)
        tokenizer = AutoTokenizer.from_pretrained(
            TOKENIZER,
            revision=TOKENIZER_REVISION,
            cache_dir=str(cache / "hf"),
        )
        pairs = measure_lengths(pd.concat(tables, ignore_index=True), tokenizer, max_tokens)
        pairs.to_parquet(cache / "features.parquet", index=False)
        write_json(cache / "audit.json", audit)
    write_json(signature_path, signature)
    pairs["within_context"] = (pairs.tc <= max_tokens) & (pairs.tr <= max_tokens)
    return pairs, audit


# 3. Separare prompt duplicati o quasi identici --------------------------------


def find_prompt_groups(pairs):
    """Collega testi con similarità TF-IDF > 0.95 e ne costruisce i gruppi.

    Il limite iniziale di 64 vicini è solo un'ottimizzazione: per le righe che lo
    raggiungono, la ricerca viene ripetuta con un limite maggiore.
    """
    vectors = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), max_features=60000, dtype=np.float32
    ).fit_transform(pairs.prompt.map(normalize))
    transpose = vectors.T.tocsr()
    parents = np.arange(len(pairs))

    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for start in range(0, len(pairs), 2048):
        pending = np.arange(start, min(start + 2048, len(pairs)))
        neighbor_limit = min(64, len(pairs))
        while len(pending):
            matches = sp_matmul_topn(
                vectors[pending], transpose, top_n=neighbor_limit, threshold=0.95, n_threads=4
            )
            saturated = []
            for row, index in enumerate(pending):
                neighbors = matches.indices[matches.indptr[row] : matches.indptr[row + 1]]
                if len(neighbors) == neighbor_limit and neighbor_limit < len(pairs):
                    saturated.append(index)
                    continue
                for neighbor in neighbors:
                    if neighbor > index:
                        parents[root(int(neighbor))] = root(int(index))
            pending = np.array(saturated, dtype=int)
            neighbor_limit = min(neighbor_limit * 2, len(pairs))
        print(f"Confronto prompt: {min(start + 2048, len(pairs))}/{len(pairs)}", flush=True)
    return np.array([root(index) for index in range(len(pairs))])


def prepare_pools(pairs, test_path, cache, audit):
    """Protegge tutto il test, separa i gruppi e costruisce la griglia 4 × 4."""
    summaries = []
    for (split, sign), group in pairs.groupby(["source_split", "chosen_longer"]):
        summaries.append(
            {
                "source_split": split,
                "chosen_longer": bool(sign),
                "before": len(group),
                "equal_length": int((group.delta == 0).sum()),
                "over_context": int((~group.within_context).sum()),
                "eligible": int(((group.delta != 0) & group.within_context).sum()),
            }
        )
    audit["length_filters"] = summaries
    # Anche un prompt test con risposte escluse deve proteggere dal leakage.
    known = set(pairs.loc[pairs.source_split == "test_prefs", "prompt_id"])
    protected = []
    for index, example in enumerate(
        pq.read_table(test_path, columns=["prompt", "prompt_id"]).to_pylist()
    ):
        if example["prompt_id"] not in known and normalize(example["prompt"]):
            placeholder = {column: "" for column in pairs.columns}
            placeholder.update(
                {
                    "prompt": example["prompt"],
                    "prompt_id": example["prompt_id"],
                    "prompt_hash": sha256(normalize(example["prompt"])),
                    "source_split": "test_prefs",
                    "source_index": index,
                    "delta": 0,
                    "within_context": False,
                }
            )
            protected.append(placeholder)
    audit["test_prompt_sentinels"] = len(protected)
    if protected:
        pairs = pd.concat([pairs, pd.DataFrame(protected)], ignore_index=True)
    audit["exact_duplicates_removed"] = int(pairs.duplicated("prompt_hash").sum())
    pairs = pairs.sort_values("source_split").drop_duplicates("prompt_hash").reset_index(drop=True)
    group_path = cache / "groups.parquet"
    if group_path.exists():
        groups = pd.read_parquet(group_path)
        assert groups.prompt_hash.tolist() == pairs.prompt_hash.tolist(), (
            "Cache dei gruppi non coerente."
        )
        pairs["group"] = groups["group"].values
    else:
        pairs["group"] = find_prompt_groups(pairs)
        pairs[["prompt_hash", "group"]].to_parquet(group_path, index=False)
    test_groups = set(pairs.loc[pairs.source_split == "test_prefs", "group"])
    overlap = (pairs.source_split == "train_prefs") & pairs.group.isin(test_groups)
    audit["train_excluded_near_test"] = int(overlap.sum())
    eligible = pairs[(pairs.delta != 0) & pairs.within_context & ~overlap].copy()
    # I segnaposto sono esclusi: ripristiniamo i tipi numerici delle righe reali.
    numeric = [
        "lp",
        "lc",
        "lr",
        "tc",
        "tr",
        "delta",
        "mean_length",
        "relative_gap",
        "margin",
        "score_chosen",
        "score_rejected",
    ]
    eligible[numeric] = eligible[numeric].apply(pd.to_numeric)
    eligible["chosen_longer"] = eligible.delta > 0
    source_train = eligible[eligible.source_split == "train_prefs"]
    random_generator = np.random.default_rng(SEED)
    groups = source_train.group.unique()
    random_generator.shuffle(groups)
    validation_groups = set(groups[: max(1, round(len(groups) * 0.15))])
    pools = {
        "train": source_train[~source_train.group.isin(validation_groups)].copy(),
        "validation": source_train[source_train.group.isin(validation_groups)].copy(),
        "test_balanced": eligible[eligible.source_split == "test_prefs"].copy(),
    }
    edges = {}
    for column in ["mean_length", "relative_gap"]:
        edges[column] = np.unique(
            np.r_[-np.inf, pools["train"][column].quantile([0.25, 0.5, 0.75]), np.inf]
        )
    for pool in pools.values():
        length_bin = pd.cut(pool.mean_length, edges["mean_length"], labels=False)
        gap_bin = pd.cut(pool.relative_gap, edges["relative_gap"], labels=False)
        pool["cell"] = length_bin.astype(str) + "_" + gap_bin.astype(str)
    return pools, edges, random_generator


# 4. Campionare nei 16 bin -----------------------------------------------------


def matching_features(pairs):
    return np.column_stack(
        [np.log1p(pairs.mean_length), pairs.relative_gap, np.log1p(pairs.lp), pairs.margin]
    )


def sample_balanced(pairs, size, random_generator):
    """Quote proporzionali per bin, con lo stesso numero di righe per ogni segno."""
    bins = []
    for _, group in pairs.groupby("cell", sort=True):
        positive, negative = group[group.chosen_longer], group[~group.chosen_longer]
        capacity = min(len(positive), len(negative))
        if capacity:
            bins.append(
                {
                    "positive": positive,
                    "negative": negative,
                    "capacity": capacity,
                    "size": len(group),
                }
            )
    if size <= 0 or size % 2:
        raise ValueError("La dimensione deve essere positiva e pari.")
    size = min(size, 2 * sum(group["capacity"] for group in bins))
    quotas = np.zeros(len(bins), dtype=int)
    for _ in range(size // 2):
        # La priorità scende a ogni assegnazione, distribuendo le quote tra i bin.
        priorities = [
            group["size"] / (quotas[index] + 1) if quotas[index] < group["capacity"] else -1
            for index, group in enumerate(bins)
        ]
        quotas[np.argmax(priorities)] += 1
    scales = matching_features(pairs).std(axis=0)
    scales[scales == 0] = 1
    weights = np.array([2.0, 2.0, 1.0, 1.0])
    selected = []
    for group, quota in zip(bins, quotas):
        if quota == 0:
            continue
        first, second = group["positive"], group["negative"]
        if len(first) > len(second):
            first, second = second, first
        anchors = first.loc[
            random_generator.choice(first.index.to_numpy(), size=quota, replace=False)
        ]
        candidates = second.iloc[random_generator.permutation(len(second))]
        # Abbinamento senza riuso, privilegiando le due misure delle risposte.
        costs = cdist(
            matching_features(anchors) / scales * weights,
            matching_features(candidates) / scales * weights,
            metric="sqeuclidean",
        )
        anchor_rows, candidate_rows = linear_sum_assignment(costs)
        selected.extend(anchors.iloc[anchor_rows].index)
        selected.extend(candidates.iloc[candidate_rows].index)
    return pairs.loc[random_generator.permutation(selected)].copy()


def select_splits(pools, random_generator, train_size, validation_size):
    """Riproduce la release esistente: parent 10000/1000, poi riduzione a 5000/500.

    Il secondo generatore mantiene la riduzione indipendente dal test. La release
    parent serve solo a conservare esattamente le coppie già selezionate.
    """
    parent_train = sample_balanced(pools["train"], PARENT_SIZES["train"], random_generator)
    parent_validation = sample_balanced(
        pools["validation"], PARENT_SIZES["validation"], random_generator
    )
    test = sample_balanced(
        pools["test_balanced"], len(pools["test_balanced"]) // 2 * 2, random_generator
    )
    subset_generator = np.random.default_rng(SEED)
    selected = {
        "train": sample_balanced(parent_train, train_size, subset_generator),
        "validation": sample_balanced(parent_validation, validation_size, subset_generator),
        "test_balanced": test,
    }
    for split, parent in [("train", parent_train), ("validation", parent_validation)]:
        baseline = pools[split].sample(n=len(parent), random_state=SEED)
        selected[split + "_random"] = baseline.sample(n=len(selected[split]), random_state=SEED)
    return selected


# 5. Verificare ed esportare ---------------------------------------------------


def verify_splits(selected, max_tokens):
    """Controlli essenziali eseguiti prima di scrivere qualsiasi export."""
    for name, pairs in selected.items():
        assert pairs.prompt_hash.is_unique
        assert (pairs.score_chosen > pairs.score_rejected).all()
        assert (pairs[["tc", "tr"]] <= max_tokens).all().all()
        if not name.endswith("_random"):
            counts = pd.crosstab(pairs.cell, pairs.chosen_longer).reindex(
                columns=[False, True], fill_value=0
            )
            assert len(counts) == 16 and (counts[False] == counts[True]).all()
    for training in ["train", "train_random"]:
        for held_out in ["validation", "validation_random", "test_balanced"]:
            assert not (set(selected[training].group) & set(selected[held_out].group))
    assert not (set(selected["validation"].group) & set(selected["test_balanced"].group))


def export_split(pairs, destination):
    """Aggiunge gli ID e salva messaggi conversazionali più metadati con testo puro."""
    pairs = pairs.copy()
    pairs["pair_id"] = [
        sha256(
            json.dumps(
                ["ultrafeedback-pair-v1", row.prompt_id, row.prompt, row.chosen, row.rejected],
                ensure_ascii=False,
                separators=(",", ":"),
            )
        )
        for row in pairs.itertuples()
    ]
    messages = pairs[EXPORT_COLUMNS].copy()
    for column, role in TEXT_ROLES.items():
        messages[column] = messages[column].map(lambda text: [{"role": role, "content": text}])
    messages.to_parquet(destination.with_suffix(".parquet"), index=False)
    messages.to_json(
        destination.with_suffix(".jsonl"), orient="records", lines=True, force_ascii=False
    )
    pairs.to_parquet(destination.with_name(destination.name + "_metadata.parquet"), index=False)


def balance_statistics(pairs):
    """Solo conteggi e budget token; i diagnostici avanzati sono opzionali."""
    return {
        "n": len(pairs),
        "chosen_longer": int(pairs.chosen_longer.sum()),
        "rejected_longer": int((~pairs.chosen_longer).sum()),
        "by_cell": pd.crosstab(pairs.cell, pairs.chosen_longer).to_dict(),
        "token_budget": {
            "response_tokens": int((pairs.lc + pairs.lr).sum()),
            "full_pair_tokens": int((pairs.tc + pairs.tr).sum()),
        },
    }


def save_results(selected, pools, edges, audit, arguments):
    output = arguments.output_dir
    output.mkdir(parents=True, exist_ok=True)
    for split, pairs in selected.items():
        export_split(pairs, output / split)
    if not (output / "test_original.parquet").exists():
        shutil.copy2(
            source_file("test_prefs", arguments.cache_dir), output / "test_original.parquet"
        )
    config = {
        "dataset": SOURCE,
        "dataset_revision": SOURCE_REVISION,
        "tokenizer": TOKENIZER,
        "tokenizer_revision": TOKENIZER_REVISION,
        "train_size": arguments.train_size,
        "val_size": arguments.val_size,
        "parent_train_size": 10000,
        "parent_val_size": 1000,
        "seed": SEED,
        "subset_seed": SEED,
        "max_tokens": arguments.max_tokens,
        "bins": 4,
        "selection_strategy": "balanced_subsample_of_parent_splits_v1",
        "export_columns": EXPORT_COLUMNS,
        "export_format": "conversational-preference-explicit-prompt-v1",
        "metadata_text_format": "plain strings",
        "pair_id_scheme": "sha256-json-utf8-ultrafeedback-pair-v1",
        "script_sha256": {"create_dataset.py": sha256(Path(__file__).read_text())},
    }
    config["pipeline_sha256"] = config["script_sha256"]["create_dataset.py"]
    config["export_pipeline_sha256"] = config["pipeline_sha256"]
    config["export_utility_sha256"] = config["pipeline_sha256"]
    write_json(output / "config.json", config)
    metrics = {
        "audit": audit,
        "training_pool_n": len(pools["train"]),
        "validation_pool_n": len(pools["validation"]),
        "selection_strategy": config["selection_strategy"],
        "parent_sizes": PARENT_SIZES,
        "reduction": {
            "train": arguments.train_size,
            "validation": arguments.val_size,
            "seed": SEED,
        },
        "bin_edges": {
            key: [float(value) if np.isfinite(value) else None for value in values]
            for key, values in edges.items()
        },
        "sizes_reduced": {"train": False, "validation": False},
    }
    for split, pairs in selected.items():
        key = {"train_random": "random_train", "validation_random": "random_validation"}.get(
            split, split
        )
        metrics[key] = balance_statistics(pairs)
    write_json(output / "metrics.json", metrics)
    rows = [
        f"| {name} | {len(selected[name])} |" for name in ["train", "validation", "test_balanced"]
    ]
    (output / "report.md").write_text(
        "# Dataset generato\n\n| Split | Coppie |\n|---|---:|\n"
        + "\n".join(rows)
        + "\n\n50/50 verificato nei 16 bin. Testi, score e ID preservati. Dettagli in metrics.json. Generare i tre plot separatamente con plot_dataset.py.\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-size", type=int, default=5000)
    parser.add_argument("--val-size", type=int, default=500)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--cache-dir", type=Path, default=ROOT / ".cache")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    arguments = parser.parse_args()
    for size, limit in [(arguments.train_size, 10000), (arguments.val_size, 1000)]:
        if size <= 0 or size % 2 or size > limit:
            parser.error(
                f"Dimensioni positive e pari, non superiori alla release parent ({limit})."
            )
    if arguments.max_tokens <= 0:
        parser.error("max-tokens deve essere positivo.")
    arguments.cache_dir.mkdir(parents=True, exist_ok=True)
    print("1/5 Fonte originale e lunghezze", flush=True)
    pairs, audit = load_features(arguments.cache_dir, arguments.max_tokens)
    print("2/5 Prompt simili, split e 16 bin", flush=True)
    pools, edges, generator = prepare_pools(
        pairs, source_file("test_prefs", arguments.cache_dir), arguments.cache_dir, audit
    )
    print("3/5 Selezione bilanciata", flush=True)
    selected = select_splits(pools, generator, arguments.train_size, arguments.val_size)
    print("4/5 Verifica di filtri, split e bilanciamento", flush=True)
    verify_splits(selected, arguments.max_tokens)
    assert len(selected["train"]) == arguments.train_size
    assert len(selected["validation"]) == arguments.val_size
    print("5/5 Export conversazionali e audit", flush=True)
    save_results(selected, pools, edges, audit, arguments)
    print({name: len(pairs) for name, pairs in selected.items()})


if __name__ == "__main__":
    main()
