import json

# Leggo il file con le risposte della run 3 (contiene sia "prima" che "dopo")
rows = json.load(open("responses_run3.json", encoding="utf-8"))

# Tengo solo la parte "prima" (modello base, adapter spento)
base = [{"prompt_id": r["prompt_id"], "prompt": r["prompt"],
         "response_before": r["response_before"],
         "finished_before": r["finished_before"]} for r in rows]

# Salvo il nuovo file
json.dump(base, open("base_responses.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(len(base))   # deve stampare 1364