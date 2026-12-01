# sampling.py
#
# ** Visti i limiti di Gemini 3.5 Flash-lite prendiamo un subset di 250 prompt 
#   Li prendiamo solo tra quelli in cui entrambe le risposte non hanno superato max_new_tokens
#
# ** NB : per tutto il codice "prima" indica modello base, "dopo" il modello DPO allineato
# 
# ** Cosa produce (3 file)
#    1) --output     : le coppie del campione, stesso formato dell'input (va al giudice e al reward model)
#    2) --stats-file : numeri riassuntivi per report e presentazione (uno per ogni run)
#    3) --ids-file   : lista dei prompt_id sorteggiati, con seed e criterio (si crea UNA volta, alla prima run)
#
# ** Idea del codice - Focus sui test
#   Dalla prima esecuzione (quella sulla run 3) prendiamo randomicamente i 250 prompts :
#       python sampling.py --input responses_run3.json --output sample_run3.json --ids-file sample_ids.json
#   Dalle run successive passiamo in input anche il file sample_ids.json che si è salvato gli id dei prompt, così avremo sempre gli stessi per le varie run
#       python sampling.py --input responses_run5.json --output sample_run5.json --ids-file sample_ids.json --reuse-ids
#
# ! Gli esempi di uso sopra sono per lavorare dal CLI, se vi tornano scomodi modificate i valori di default sotto e lanciate solo il file mettendo default al posto di required

# imports
import argparse
import json
import os
import random
import statistics

# ! Impostare qua i path se non volete passarli da CLI
DEFAULT_INPUT = "data_/responses_run06.json"           # responses.json di generate_responses.py
DEFAULT_OUTPUT = "data_/sample_run06.json"             # coppie del campione
DEFAULT_STATS_FILE = "data_/sample_stats_run06.json"   # Info utili 
DEFAULT_IDS_FILE = "data_/sample_ids.json"            # lista dei prompt_id del campione
DEFAULT_N = 250                                       # quante coppie
DEFAULT_SEED = 42                                     # ! seme del sorteggio - SE MODIFICATO COMUNICARLO SUBITO

def pct(part, total):
    """Percentuale con un decimale (0 se il totale è 0)."""
    return round(100 * part / total, 1) if total else 0.0

def length_stats(rows):
    """Lunghezze delle risposte in CARATTERI (una stima: i token si contano poi col tokenizer Qwen)."""
    before = [len(r["response_before"]) for r in rows]
    after = [len(r["response_after"]) for r in rows]
    return {
        "caratteri_medi_prima": round(statistics.mean(before)),
        "caratteri_medi_dopo": round(statistics.mean(after)),
        "caratteri_mediana_prima": round(statistics.median(before)),
        "caratteri_mediana_dopo": round(statistics.median(after)),
        # Nella stessa coppia: la risposta dopo il DPO è più lunga, più corta o uguale a quella del base?
        "dopo_piu_lunga": sum(a > b for a, b in zip(after, before)),
        "dopo_piu_corta": sum(a < b for a, b in zip(after, before)),
        "dopo_stessa_lunghezza": sum(a == b for a, b in zip(after, before)),
    }

def summarize(rows):
    """Numeri riassuntivi di un gruppo di coppie (l'intero file oppure il campione)."""
    n = len(rows)
    cut_before = sum(not r["finished_before"] for r in rows)    # risposte base tagliate dal limite
    cut_after = sum(not r["finished_after"] for r in rows)      # risposte con adapter tagliate dal limite
    identical = sum(r["response_before"].strip() == r["response_after"].strip() for r in rows)
    return {
        "coppie": n,
        "troncate_prima": cut_before,
        "troncate_prima_pct": pct(cut_before, n),
        "troncate_dopo": cut_after,
        "troncate_dopo_pct": pct(cut_after, n),
        "coppie_identiche": identical,    # il giudice le segna pareggio senza chiamare l'API
        **length_stats(rows),
    }

def save_json(path, data):
    """Scrive un file json (crea la cartella se manca)."""
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=DEFAULT_INPUT)            # responses.json di generate_responses.py
    parser.add_argument("--output", default=DEFAULT_OUTPUT)          # file del campione, stesso formato dell'input
    parser.add_argument("--stats-file", default=DEFAULT_STATS_FILE)  # numeri per la presentazione
    parser.add_argument("--ids-file", default=DEFAULT_IDS_FILE)      # lista dei prompt_id del campione
    parser.add_argument("--n", type=int, default=DEFAULT_N)          # quante coppie (solo al sorteggio)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)    # seme del sorteggio (solo al sorteggio)
    parser.add_argument("--reuse-ids", action="store_true")          # usa gli id già salvati, senza sorteggiare
    args = parser.parse_args()

    with open(args.input, encoding="utf-8") as f:
        rows = json.load(f)
    print(f"{len(rows)} coppie nel file")

    # Controllo: ogni prompt_id deve comparire una sola volta, altrimenti il dizionario sotto sbaglia
    assert len({r["prompt_id"] for r in rows}) == len(rows), "prompt_id duplicati"

    # Protezione: se la lista degli id esiste già non la sovrascrivo per errore
    if not args.reuse_ids and os.path.exists(args.ids_file):
        raise SystemExit(f"{args.ids_file} esiste già: aggiungi --reuse-ids per riusarlo, oppure cancellalo")

    # Candidate = coppie in cui ENTRAMBE le risposte sono finite da sole
    pool = [r for r in rows if r["finished_before"] and r["finished_after"]]
    print(f"Candidate (entrambe finite): {len(pool)} su {len(rows)}")

    if args.reuse_ids:
        # Riuso la lista salvata: nessun sorteggio (per le run successive)
        with open(args.ids_file, encoding="utf-8") as f:
            ids_info = json.load(f)
        ids = ids_info["prompt_ids"]
    else:
        assert args.n <= len(pool), "il campione richiesto supera le candidate"

        # Ordine fisso per prompt_id, così il seed dà sempre lo stesso campione
        pool_sorted = sorted(pool, key=lambda r: str(r["prompt_id"]))
        sample = random.Random(args.seed).sample(pool_sorted, args.n)
        ids = sorted(r["prompt_id"] for r in sample)

        # Salvataggio della lista degli id con le informazioni per riprodurla
        ids_info = {
            "n": args.n,
            "seed": args.seed,
            "criterio": "entrambe le risposte (prima e dopo) finite da sole",
            "file_di_origine": args.input,
            "totale_coppie": len(rows),
            "candidate": len(pool),
            "prompt_ids": ids,
        }
        save_json(args.ids_file, ids_info)

    # Costruzione del campione nello stesso ordine della lista (errore chiaro se manca qualche id)
    by_id = {r["prompt_id"]: r for r in rows}
    missing = [i for i in ids if i not in by_id]
    assert not missing, f"{len(missing)} prompt_id del campione non sono nel file di input"
    sample_rows = [by_id[i] for i in ids]
    save_json(args.output, sample_rows)

    # File con i numeri per la presentazione: intero file, candidate e campione a confronto
    stats = {
        "file_di_origine": args.input,
        "campionamento": {
            "n": ids_info["n"],
            "seed": ids_info["seed"],
            "criterio": ids_info["criterio"],
            "ids_file": args.ids_file,
            "ids_riusati": args.reuse_ids,    # False = sorteggio fatto con questa run
        },
        "intero_file": summarize(rows),
        "candidate_entrambe_finite": {"coppie": len(pool), "pct_sul_totale": pct(len(pool), len(rows))},
        "campione": summarize(sample_rows),
    }
    save_json(args.stats_file, stats)

    # Riepilogo a schermo
    camp = stats["campione"]
    print(f"Campione: {camp['coppie']} coppie in {args.output}")
    print(f"Tagliate nel campione -> prima: {camp['troncate_prima']}, dopo: {camp['troncate_dopo']}")
    print(f"Coppie identiche nel campione: {camp['coppie_identiche']}")
    print(f"Numeri per la presentazione in {args.stats_file}")


if __name__ == "__main__":
    main()
