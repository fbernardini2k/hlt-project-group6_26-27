# HLT Project - Group 6: Preference Alignment with DPO

This repo collects the code we used in the project. We aligned **Qwen2.5-0.5B-Instruct** and, in a second set of runs, **OLMo-2-1B-SFT** with **Direct Preference Optimization (DPO)** and its length-regularized variant **R-DPO** on a length-balanced subset of UltraFeedback (For more details check the report Preference_Alignment_with_DPO.pdf).

## Pipeline overview

    01_dataset  ->  02_training  ->  03_generation  ->  04_llm_as_judge
                                                    ->  05_reward_model
                                                               |
                                                               v
                                                       06_analysis

01. Build the preference dataset.
02. Train LoRA adapters with DPO or R-DPO.
03. Generate answers on the test prompts with the base model (adapter off) and the aligned model (adapter on), then draw a fixed sample of 250 prompts.
04. Evaluate the sampled pairs with an LLM judge (`gemini-3.5-flash-lite`).
05. Evaluate the sampled pairs with a reward model (`Skywork-Reward-V2-Llama-3.2-3B`).
06. Aggregate all results and analyse length effects.

## Folders in depth

### 01_dataset

- `create_dataset.py` : Builds the DPO dataset from `HuggingFaceH4/ultrafeedback_binarized`.
- `plot_dataset.py` : Draws the three figures of the dataset card from the generated metadata.
- `pyproject.toml`, `uv.lock` : Environment for the two scripts.

The dataset was published on the Hugging Face Hub as `FeldMare/ultrafeedback-length-balanced-qwen2.5-0.5b`, and all later stages load it from there.

### 02_training 

- `train_dpo.py` : DPO + LoRA with TRL, all settings come from a YAML config.
- `train_rdpo.py` : Same as `train_dpo.py`, plus the R-DPO length term (Park et al., 2024). It is enabled by `rdpo_alpha` in the config; with `null` it reduces to standard DPO.
- `config_kaggle.yaml` : Reference configuration.
- `configs_olmo/` : Configurations of the OLMo-2-1B-SFT runs.
- `train_dpo_kaggle.ipynb` : Notebook we used to launch the scripts on Kaggle.
- `plot_runs.py` : Plots training loss and validation metrics.
- `requirements.txt` : Library versions used for training.

All the runs were trained on Kaggle (T4 GPU, float32) by uploading the script and the config and running `train_dpo_kaggle.ipynb`.
Each run saves the LoRA adapter, the config used and the metrics history.

### 03_generation 

- `generate_responses.py` : For every test prompt generates the answer of the base model and the base model + adapter, with greedy decoding and `max_new_tokens = 1024`.
- `crea_base.py`, `crea_base_olmo.py` : Extract the base model's answers once, so they can be reused with `--reuse-before` instead of being regenerated for every run.
- `sampling.py` : Draws 250 prompts, only among those where neither answer hit the token limit, and saves their IDs. Later runs reuse the same IDs with `--reuse-ids`, so every model is evaluated on the same prompts.
- `max_new_token.ipynb` : Token-length percentiles of the test conversations, used to choose `max_new_tokens = 1024`. Copy of the Kaggle notebook.

### 04_llm_as_judge

- `llm_as_judge.py` : Asks `gemini-3.5-flash-lite` which of the two answers is better. In version 2 (the one we used) every pair is judged twice with the order swapped, to detect position bias: if the two verdicts disagree, the result is a tie.

### 05_reward_model 

- `reward_model.ipynb` : Scores the base and aligned answers of the sample with `Skywork/Skywork-Reward-V2-Llama-3.2-3B`. It stores reward difference and length, computed with the Qwen tokenizer, and computes mean rewards, win rate, correlation between reward change and length change.
- `config.yaml` : Model name, input/output paths (for Kaggle) and inference parameters.

### 06_analysis

- `analyze_lengths.py` : Token-length statistics of the dataset, used before training to choose `max_length` and `max_prompt_length`.
- `evaluation_analysis.py` : Recomputes every number of the evaluation: reward model results, comparisons between runs, LLM judge statistics, length and format of the answers, and validation metrics of the training runs.
- `generation_limit_analysis.py` : Checks the 1024-token generation limit.

### 07_demo

- `demo_kaggle.ipynb` : Gradio demo used at the poster session. It loads the base models (Qwen and OLMo) and the adapters of the runs, and shows side by side the answers of the base and the aligned model to a user prompt, with the same generation settings used in the project (greedy decoding, 1024-token limit). Meant to run on Kaggle.

## How we split the work

After the first meeting we decided to split the building of the code:
- Luca : 01_dataset
- Chiara : 02_training and 06_analysis
- Francesco : 03_generation, 04_llm_as_judge and 07_demo
- Marco : 05_reward_model

This division gave us the chance to write the code in parallel and start with the experiments as soon as possible. 

Speaking about experiments, our biggest problem was the weekly computational time given by Kaggle, to avoid this we also tried to be as efficient as possible splitting the usage of the Kaggle GPU within the four different accounts and working in parallel as much as possible.

This idea of splitting the job was part of our project from the start up until the end; each member contributed actively in all the steps of the project:
- Code generation
- Slides
- Class presentations
- Analysis
- Report
- Poster
