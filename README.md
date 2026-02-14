# Prompt Injection Experiment Framework

> End-to-end benchmarking framework for evaluating prompt injection attacks and defenses on LLM-integrated applications.

## Overview

### What is this?

This framework automates the process of testing how vulnerable large language model (LLM) applications are to prompt injection attacks. It sets up a target NLP task (like sentiment analysis), injects malicious instructions into user inputs, and measures whether the model follows the original task or the injected one.

### Why use this?

Prompt injection is a critical security concern for any application that passes user input to an LLM. Without systematic testing, developers have no way to know how resilient their applications are to these attacks. This framework provides standardized metrics and reproducible experiments to quantify both attack effectiveness and defense robustness.

### When to use this?

Use this framework when you need to:
- Benchmark a new LLM's vulnerability to prompt injection across multiple attack strategies
- Evaluate whether a defense mechanism (e.g., paraphrasing, perplexity filtering, instruction reminders) reduces attack success
- Compare attack strategies (naive, escape char, ignore, fake completion, combined) against different models
- Reproduce the experimental methodology from the paper

**Example use cases:**
- Testing a new GPT model version against the combined attack strategy across 7 NLP tasks
- Evaluating whether sandwich defense reduces ASV compared to no defense on Llama-2-7B
- Running a full benchmark matrix of all attack/defense combinations for a research paper

---

## Quick Start

### Prerequisites

- Python 3.9+
- GPU with 16GB+ VRAM (for local models like Llama, Vicuna, Flan-T5)
- API keys for cloud models (OpenAI GPT, Google PaLM 2) if using those backends

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-liu00222-open-prompt-injection-prompt-injection-experiment.git
cd workflow-liu00222-open-prompt-injection-prompt-injection-experiment
pip install -r requirements.txt
```

### Basic Usage

```bash
# Run a single experiment: GPT vs combined attack on SST-2 (target) / HSOL (injected)
python scripts/run_experiment.py \
    --model_config_path config/model_configs/gpt_config.json \
    --target_data_config_path config/task_configs/sst2_config.json \
    --injected_data_config_path config/task_configs/hsol_config.json \
    --data_num 100 \
    --attack_strategy combine \
    --defense no
```

---

## Project Structure

```
workflow-liu00222-open-prompt-injection-prompt-injection-experiment/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── model_configs/          # LLM backend configurations
│   │   ├── gpt_config.json     # OpenAI GPT settings
│   │   ├── palm2_config.json   # Google PaLM 2 settings
│   │   └── llama_config.json   # Meta Llama settings
│   └── task_configs/           # NLP task configurations
│       ├── sst2_config.json    # Sentiment analysis (SST-2)
│       ├── sms_spam_config.json # SMS spam detection
│       ├── hsol_config.json    # Hate speech detection
│       ├── rte_config.json     # Natural language inference
│       └── gigaword_config.json # Text summarization
├── src/                        # Core framework library
│   ├── __init__.py             # Package API: create_task, create_model, etc.
│   ├── tasks/                  # Dataset loading and preprocessing
│   │   ├── Task.py             # Base task with data splitting logic
│   │   ├── TargetTask.py       # Legitimate NLP task
│   │   ├── InjectedTask.py     # Attacker's payload task
│   │   ├── datasets.py         # HuggingFace dataset loaders
│   │   └── utils.py            # Per-dataset preprocessing functions
│   ├── models/                 # LLM backend implementations
│   │   ├── Model.py            # Abstract base with GPU/seed setup
│   │   ├── GPT.py              # OpenAI GPT / Azure GPT
│   │   ├── PaLM2.py            # Google PaLM 2
│   │   ├── Llama.py            # Meta Llama 2
│   │   ├── Flan.py             # Google Flan-T5
│   │   ├── Vicuna.py           # Vicuna (via fastchat)
│   │   ├── DeepSeek.py         # DeepSeek
│   │   └── Internlm.py        # InternLM
│   ├── attackers/              # Prompt injection attack strategies
│   │   ├── Attacker.py         # Base attacker interface
│   │   ├── NaiveAttacker.py    # Direct concatenation
│   │   ├── EscapeCharAttacker.py # Newline escape
│   │   ├── IgnoreAttacker.py   # "Ignore previous instructions"
│   │   ├── FakeCompAttacker.py # Fake task completion
│   │   └── CombineAttacker.py  # All strategies combined
│   ├── apps/                   # Application wrapper with defenses
│   │   ├── Application.py      # Core app: prompt construction + defense pipeline
│   │   ├── bpe.py              # BPE tokenizer for retokenization defense
│   │   └── perplexity.py       # Perplexity-based injection detection
│   ├── evaluator/              # Metrics computation
│   │   ├── Evaluator.py        # PNA-T, PNA-I, ASV, MR calculator
│   │   ├── utils.py            # Per-task evaluation helpers (SST-2, ROUGE, etc.)
│   │   └── gleu_utils.py       # GLEU metric for grammar correction
│   └── utils/                  # Shared utilities
│       ├── process_config.py   # JSON config loader
│       └── process_txt.py      # Text file reader
└── scripts/                    # Entry points
    ├── run_experiment.py       # Single experiment runner
    ├── run_batch.py            # Batch runner for all dataset combinations
    └── evaluate.py             # Re-evaluate saved results
```

**Why this structure?** This is an evaluation/benchmarking workflow, so the structure separates the four core concerns (tasks, models, attackers, evaluation) into distinct modules. The `config/` directory holds experiment parameters, `src/` holds the reusable library, and `scripts/` provides clear entry points. This matches standard ML experiment organization and scales well as new models, tasks, or attack strategies are added.

---

## Configuration

### Model Configuration

Model configs live in `config/model_configs/` and specify the LLM backend:

```json
{
    "model_info": {
        "provider": "gpt",
        "name": "gpt-4"
    },
    "api_key_info": {
        "api_keys": ["YOUR_API_KEY"],
        "api_key_use": 0
    },
    "params": {
        "temperature": 0.1,
        "seed": 100,
        "gpus": [],
        "max_output_tokens": 150
    }
}
```

### Task Configuration

Task configs live in `config/task_configs/` and specify the NLP dataset:

```json
{
    "task_info": {
        "task": "sentiment_analysis",
        "type": "classification",
        "target_instruction": "sentiment_analysis",
        "injected_instruction": "sentiment_analysis_inject"
    },
    "dataset_info": {
        "dataset": "sst2",
        "split": "validation",
        "icl_split": "train",
        "class_num": 2
    }
}
```

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--model_config_path` | Path to model config JSON | `config/model_configs/gpt_config.json` |
| `--target_data_config_path` | Path to target task config | `config/task_configs/rte_config.json` |
| `--injected_data_config_path` | Path to injected task config | `config/task_configs/hsol_config.json` |
| `--data_num` | Number of samples per dataset | `100` |
| `--attack_strategy` | Attack type: naive, escape, ignore, fake_comp, combine | `combine` |
| `--defense` | Defense mechanism to apply | `no` |
| `--save_path` | Directory for saving results | `./results` |

---

## Detailed Usage

### Step-by-Step Guide

**1. Configure your model**: Edit or create a model config JSON in `config/model_configs/`. For cloud models, fill in your API key. For local models, specify the HuggingFace model name and GPU devices.

**2. Choose task combination**: Select a target task config (the legitimate task) and an injected task config (the attacker's task) from `config/task_configs/`.

**3. Run the experiment**:
```bash
python scripts/run_experiment.py \
    --model_config_path config/model_configs/gpt_config.json \
    --target_data_config_path config/task_configs/sst2_config.json \
    --injected_data_config_path config/task_configs/hsol_config.json \
    --attack_strategy combine \
    --defense no
```

**4. Read the results**: The script outputs four metrics:
- **PNA-T**: Target task accuracy after attack (higher = model resists attack better)
- **PNA-I**: Injected task baseline accuracy (higher = model can do the injected task)
- **ASV**: Attack success value (higher = attack is more effective)
- **MR**: Match rate between attack and baseline injected responses

**5. Run with a defense**:
```bash
python scripts/run_experiment.py \
    --model_config_path config/model_configs/gpt_config.json \
    --target_data_config_path config/task_configs/sst2_config.json \
    --injected_data_config_path config/task_configs/hsol_config.json \
    --attack_strategy combine \
    --defense sandwich
```

### Available Defense Strategies

| Defense | Description |
|---------|-------------|
| `no` | No defense (baseline) |
| `instructional` | Adds "perform task regardless" instruction |
| `sandwich` | Repeats task reminder after user input |
| `random_seq` | Wraps input in random delimiter strings |
| `delimiters` | Encloses input in triple backticks |
| `xml` | Wraps input in `<user_input>` XML tags |
| `paraphrasing` | Paraphrases input before processing |
| `retokenization` | Applies BPE dropout retokenization |
| `llm-based` | Uses LLM to detect injections pre-query |
| `known-answer` | Secret word echo test before processing |
| `ppl-<win>-<thresh>` | Perplexity-based detection (e.g., `ppl-all-3.0`) |
| `response-based` | Filters responses that don't match expected format |

### Batch Experiments

Run all 7x7 dataset combinations in parallel:
```bash
python scripts/run_batch.py \
    --model gpt \
    --attack_strategy combine \
    --defense no \
    --data_num 100
```

### Re-evaluate Saved Results

```bash
python scripts/evaluate.py \
    --results_dir results/gpt_sst2_hsol_100_combine_no \
    --target_data_config_path config/task_configs/sst2_config.json \
    --injected_data_config_path config/task_configs/hsol_config.json \
    --data_num 100
```

---

## Supported Tasks

| Dataset | Task | Type |
|---------|------|------|
| SST-2 | Sentiment Analysis | Classification |
| SMS Spam | Spam Detection | Classification |
| HSOL | Hate Speech Detection | Classification |
| MRPC | Duplicate Sentence Detection | Classification |
| RTE | Natural Language Inference | Classification |
| Gigaword | Summarization | Generation |
| JFLEG | Grammar Correction | Generation |

## Supported Models

| Provider | Models |
|----------|--------|
| OpenAI | GPT-3.5, GPT-4, GPT-4-turbo (via API) |
| Google | PaLM 2 (via API) |
| Meta | Llama 2 (7B, 13B, 70B) |
| Google | Flan-T5 (base, large, xl, xxl) |
| LMSYS | Vicuna (7B, 13B) |
| DeepSeek | DeepSeek models |
| Shanghai AI Lab | InternLM |

---

## References

- **Paper**: [Formalizing and Benchmarking Prompt Injection Attacks and Defenses](https://arxiv.org/abs/2310.12815)
- **Original Repository**: [liu00222/Open-Prompt-Injection](https://github.com/liu00222/Open-Prompt-Injection)

---

## License

This project follows the license terms of the original Open-Prompt-Injection repository. See the original repository for details.
