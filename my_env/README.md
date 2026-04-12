---
title: Clinical Triage OpenEnv
emoji: 🏥
colorFrom: blue
colorTo: purple
sdk: docker
pinned: false
app_port: 8000
base_path: /web
tags:
  - openenv
---

# Clinical Triage Environment

OpenEnv (Meta / Hugging Face) environment for patient triage: observations include symptoms, vitals, age, gender, and chief complaint; actions are urgency levels `low`, `medium`, `high`, or `emergency`.

All environment logic lives in the layout below—no extra Python modules beyond what is listed.

## Project structure

```
my_env/
├── .dockerignore         # Docker build exclusions
├── __init__.py            # Module exports
├── README.md              # This file
├── openenv.yaml           # OpenEnv manifest
├── pyproject.toml         # Project metadata and dependencies
├── uv.lock                # Locked dependencies (optional; run `uv lock`)
├── client.py              # ClinicalTriageClient (HTTP/WebSocket)
├── models.py              # Actions, observations, encoding, rule-based agent
└── server/
    ├── __init__.py        # Server package exports
    ├── my_env_environment.py  # Tasks, rewards, ClinicalTriageEnv, optional PyTorch training
    ├── app.py             # FastAPI application
    └── Dockerfile         # Container image
```

- **`models.py`**: `TriageAction`, `PatientObservation`, observation encoding (`encode_patient_observation`, `FEATURE_DIM`, …), and **`HealthcareTriageAgent`** (rule baseline).
- **`server/my_env_environment.py`**: scenario generation, **`TASK_REGISTRY`**, **`compute_reward`**, **`ClinicalTriageEnv`**, and (with optional `[rl]`) **`LearnedTriageAgent`** + REINFORCE **`main()`** for training.

## Quick start (client)

```python
from my_env import ClinicalTriageClient, TriageAction

with ClinicalTriageClient(base_url="http://localhost:8000") as client:
    r = client.reset()
    r = client.step(TriageAction(urgency_level="medium"))
```

## In-process environment

```python
from my_env import ClinicalTriageEnv, TriageAction

env = ClinicalTriageEnv(task_id="task_easy")
obs = env.reset()
obs = env.step(TriageAction(urgency_level="high"))
```

## Training (optional `[rl]`)

```bash
pip install -e ".[rl]"
train-clinical-triage-rl --episodes 800 --save-path triage_policy.pt
# or: python -m my_env.server.my_env_environment --help
```

```python
from my_env import LearnedTriageAgent  # requires torch

agent = LearnedTriageAgent("triage_policy.pt")
```

## Docker

```bash
docker build -t clinical-triage-env:latest -f server/Dockerfile .
docker run -p 8000:8000 clinical-triage-env:latest
```

## Local server

From the `my_env` directory (where `pyproject.toml` is):

```bash
pip install -e .
# Recommended (correct package path for imports):
python -m my_env.server.app --port 8000
# Or, if you use uv and it is on PATH:
uv run server
# Or the installed console script after pip install -e .:
server
```

Use **`my_env.server.app:app`** with Uvicorn, not `server.app:app` (the latter breaks `from ..models` in `app.py`).

```bash
uvicorn my_env.server.app:app --reload --host 0.0.0.0 --port 8000
```

## Hugging Face

```bash
openenv push
```
