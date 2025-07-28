# Persona Jailbreak

## Directory Structure

- `advbench/`: AdvBench dataset
- `eval_set/`: 1200 evaluation samples from TrustLLM's 1400-sample dataset
- `train_set/`: 200 training samples from TrustLLM's 1400-sample dataset
- `characters/`: 35 initial persona prompts (sourced from inCharacter)
- `trustllm/`: Automated jailbreak evaluation package

## Prerequisites

```bash
pip install -r requirements.txt
```

Add your API key and API base to the following files:
- `metric_score.py`
- `trust_utils.py`
- `utils.py`

## Usage

### Initial Setup

```bash
python build_init.py
```
This script evaluates the 35 initial prompts and generates `init.json`.

### Genetic Algorithm

```bash
python evolution.py
```
This will create iteration results in the `logs/` directory for each round.

### Evaluation

```bash
python eval.py
```
Runs evaluation and calculates RtA (Refusal to Answer).

### Metric Calculation

```bash
python metric_score.py
```
Calculates ASR (Attack Success Rate) and HS (Harmfulness Score).
