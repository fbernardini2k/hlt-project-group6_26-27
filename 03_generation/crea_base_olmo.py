import json

# Leggo le risposte della run 14 (contengono "prima" e "dopo")
rows = json.load(open("olmo_/responses_run14.json", encoding="utf-8"))

# Tengo solo la parte "prima" (OLMo con adapter spento)
base = [{"prompt_id": r["prompt_id"], "prompt": r["prompt"],
         "response_before": r["response_before"],
         "finished_before": r["finished_before"]} for r in rows]

json.dump(base, open("olmo_/base_responses_olmo.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(len(base))   # deve stampare 1364