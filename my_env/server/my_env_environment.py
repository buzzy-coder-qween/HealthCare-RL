# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
Clinical triage environment: scenarios, rewards, OpenEnv Environment, and optional PyTorch training.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple, Union
from uuid import uuid4

from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import State

try:
    from ..models import (
        FEATURE_DIM,
        PatientObservation,
        TriageAction,
        encode_patient_observation,
        index_to_urgency,
    )
except ImportError:
    from models import (
        FEATURE_DIM,
        PatientObservation,
        TriageAction,
        encode_patient_observation,
        index_to_urgency,
    )


# --- Task scenarios and reward (environment dynamics) ---


class TriageTask:
    def __init__(self, task_id: str, total_patients: int, difficulty: str):
        self.task_id = task_id
        self.total_patients = total_patients
        self.difficulty = difficulty

    def generate_scenario(self) -> Dict[str, Any]:
        import random as _r

        symptom_sets = {
            'low': [
                ['mild headache', 'sore throat'],
                ['minor rash', 'mild nausea'],
                ['back pain', 'fatigue'],
                ['cough', 'runny nose']
            ],
            'medium': [
                ['fever', 'cough', 'fatigue'],
                ['chest pain', 'shortness of breath'],
                ['severe headache', 'nausea', 'dizziness'],
                ['abdominal pain', 'vomiting']
            ],
            'high': [
                ['severe chest pain', 'difficulty breathing', 'sweating'],
                ['confusion', 'severe headache', 'seizure'],
                ['severe allergic reaction', 'swelling', 'difficulty breathing'],
                ['high fever', 'rigors', 'tachycardia']
            ],
            'emergency': [
                ['unconscious', 'not breathing', 'cyanosis'],
                ['no pulse', 'gasping', 'unresponsive'],
                ['severe bleeding', 'altered mental status', 'pale'],
                ['anaphylaxis', 'stridor', 'facial swelling']
            ]
        }

        vital_ranges = {
            'low': {
                'temp': (97.0, 99.0),
                'bp_systolic': (100, 130),
                'bp_diastolic': (60, 85),
                'heart_rate': (60, 90),
                'resp_rate': (12, 20)
            },
            'medium': {
                'temp': (99.0, 102.0),
                'bp_systolic': (130, 160),
                'bp_diastolic': (85, 100),
                'heart_rate': (90, 120),
                'resp_rate': (20, 30)
            },
            'high': {
                'temp': (102.0, 105.0),
                'bp_systolic': (160, 195),
                'bp_diastolic': (100, 118),
                'heart_rate': (120, 155),
                'resp_rate': (30, 45)
            },
            'emergency': {
                'temp': (96.0, 106.0),
                'bp_systolic': (70, 210),
                'bp_diastolic': (40, 125),
                'heart_rate': (35, 175),
                'resp_rate': (6, 48)
            }
        }

        expected_urgency = _r.choices(
            ['low', 'medium', 'high', 'emergency'],
            weights=[0.34, 0.30, 0.26, 0.10],
            k=1,
        )[0]

        symptoms = _r.choice(symptom_sets[expected_urgency])
        vitals_range = vital_ranges[expected_urgency]

        vitals = {
            'temperature': round(_r.uniform(*vitals_range['temp']), 1),
            'blood_pressure': f"{_r.randint(*vitals_range['bp_systolic'])}/{_r.randint(*vitals_range['bp_diastolic'])}",
            'heart_rate': _r.randint(*vitals_range['heart_rate']),
            'respiratory_rate': _r.randint(*vitals_range['resp_rate']),
            'oxygen_saturation': (
                _r.randint(95, 100)
                if expected_urgency == 'low'
                else _r.randint(88, 96)
                if expected_urgency == 'medium'
                else _r.randint(82, 93)
                if expected_urgency == 'high'
                else _r.randint(72, 88)
            )
        }

        return {
            'patient_id': f'patient_{_r.randint(1000, 9999)}',
            'symptoms': symptoms,
            'vitals': vitals,
            'expected': expected_urgency,
            'age': _r.randint(18, 90),
            'gender': _r.choice(['M', 'F']),
            'chief_complaint': _r.choice([
                'Chest pain', 'Shortness of breath', 'Abdominal pain',
                'Headache', 'Fever', 'Injury', 'Nausea', 'Dizziness'
            ])
        }


TASK_REGISTRY: Dict[str, TriageTask] = {
    'task_easy': TriageTask('task_easy', 10, 'easy'),
    'task_medium': TriageTask('task_medium', 20, 'medium'),
    'task_hard': TriageTask('task_hard', 30, 'hard'),
}


def compute_reward(predicted_urgency: str, expected_urgency: str) -> float:
    urgency_levels = {'low': 0, 'medium': 1, 'high': 2, 'emergency': 3}

    if predicted_urgency == expected_urgency:
        return 1.0
    if abs(urgency_levels.get(predicted_urgency, 0) - urgency_levels.get(expected_urgency, 0)) == 1:
        return 0.5
    return -0.5


# --- OpenEnv Environment ---


class ClinicalTriageEnv(Environment):
    """Healthcare triage RL environment (symptoms + vitals -> urgency)."""

    SUPPORTS_CONCURRENT_SESSIONS: bool = True

    def __init__(self, task_id: str = 'task_easy'):
        self.task = TASK_REGISTRY[task_id]
        self.state_data: Dict[str, Any] = {}
        self.history: List[Dict[str, Any]] = []
        self._state = State(episode_id=str(uuid4()), step_count=0)

    def reset(self) -> PatientObservation:
        self.state_data = self.task.generate_scenario()
        self.history = []
        self._state = State(episode_id=str(uuid4()), step_count=0)
        return self._make_observation()

    def step(self, action: TriageAction) -> PatientObservation:  # type: ignore[override]
        reward = compute_reward(action.urgency_level, self.state_data['expected'])

        self.history.append({
            'action': action.urgency_level,
            'expected': self.state_data['expected'],
            'reward': reward
        })

        self._state.step_count += 1
        done = len(self.history) >= self.task.total_patients

        if done:
            final_score = sum(h['reward'] for h in self.history)
            return PatientObservation(
                patient_id=self.state_data.get('patient_id', ''),
                symptoms=self.state_data.get('symptoms', []),
                vitals=self.state_data.get('vitals', {}),
                age=self.state_data.get('age', 0),
                gender=self.state_data.get('gender', ''),
                chief_complaint=self.state_data.get('chief_complaint', ''),
                step_count=self._state.step_count,
                total_patients=self.task.total_patients,
                done=True,
                reward=reward,
                metadata={"final_score": final_score, "history": self.history}
            )
        self.state_data = self.task.generate_scenario()
        obs = self._make_observation()
        obs.reward = reward
        return obs

    def _make_observation(self) -> PatientObservation:
        return PatientObservation(
            patient_id=self.state_data.get('patient_id', ''),
            symptoms=self.state_data.get('symptoms', []),
            vitals=self.state_data.get('vitals', {}),
            age=self.state_data.get('age', 0),
            gender=self.state_data.get('gender', ''),
            chief_complaint=self.state_data.get('chief_complaint', ''),
            step_count=self._state.step_count,
            total_patients=self.task.total_patients,
            done=False,
            reward=0.0,
            metadata={"task_id": self.task.task_id}
        )

    @property
    def state(self) -> State:
        return self._state

    def get_task_state(self) -> dict:
        return {
            'step': len(self.history),
            'history': self.history,
            'task': self.task.task_id,
            'episode_id': self._state.episode_id,
            'step_count': self._state.step_count
        }


# --- Optional PyTorch: learned policy + REINFORCE training ([rl] extra) ---

try:
    import numpy as np
    import torch
    import torch.nn as nn
    from torch.distributions import Categorical
    _TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover
    _TORCH_AVAILABLE = False

N_ACTIONS = 4


if _TORCH_AVAILABLE:

    class TriagePolicyMLP(nn.Module):
        def __init__(
            self,
            obs_dim: int = FEATURE_DIM,
            n_actions: int = N_ACTIONS,
            hidden_dim: int = 128,
        ) -> None:
            super().__init__()
            self.obs_dim = obs_dim
            self.n_actions = n_actions
            self.hidden_dim = hidden_dim
            self.net = nn.Sequential(
                nn.Linear(obs_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, n_actions),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x)

    def save_triage_policy(model: TriagePolicyMLP, path: Union[str, Path]) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload: Dict[str, Any] = {
            "state_dict": model.state_dict(),
            "obs_dim": model.obs_dim,
            "n_actions": model.n_actions,
            "hidden_dim": model.hidden_dim,
        }
        torch.save(payload, p)

    def load_triage_policy(
        path: Union[str, Path],
        device: Union[str, torch.device] = "cpu",
    ) -> TriagePolicyMLP:
        ckpt = torch.load(path, map_location=device)
        model = TriagePolicyMLP(
            obs_dim=int(ckpt.get("obs_dim", FEATURE_DIM)),
            n_actions=int(ckpt.get("n_actions", N_ACTIONS)),
            hidden_dim=int(ckpt.get("hidden_dim", 128)),
        )
        model.load_state_dict(ckpt["state_dict"])
        return model

    class LearnedTriageAgent:
        def __init__(
            self,
            model_path: str,
            *,
            device: str = "cpu",
            deterministic: bool = True,
        ) -> None:
            self._device = torch.device(device)
            self._policy = load_triage_policy(model_path, device=self._device)
            self._policy.eval()
            self._deterministic = deterministic

        def act(self, observation: Union[PatientObservation, dict[str, Any]]) -> TriageAction:
            with torch.no_grad():
                vec = encode_patient_observation(observation)
                x = torch.as_tensor(vec, dtype=torch.float32, device=self._device).unsqueeze(0)
                logits = self._policy(x)
                if self._deterministic:
                    idx = int(torch.argmax(logits, dim=-1).item())
                else:
                    idx = int(Categorical(logits=logits).sample().item())
            return TriageAction(urgency_level=index_to_urgency(idx))

    def _set_seed(seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

    def _run_episode(
        env: ClinicalTriageEnv,
        policy: TriagePolicyMLP,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        obs = env.reset()
        log_probs: List[torch.Tensor] = []
        rewards: List[float] = []
        done = False
        while not done:
            vec = encode_patient_observation(obs)
            x = torch.as_tensor(vec, dtype=torch.float32, device=device).unsqueeze(0)
            logits = policy(x)
            dist = Categorical(logits=logits)
            action = dist.sample()
            log_probs.append(dist.log_prob(action))
            obs = env.step(TriageAction(urgency_level=index_to_urgency(int(action))))
            rewards.append(float(obs.reward))
            done = bool(obs.done)
        return torch.stack(log_probs), torch.tensor(rewards, device=device, dtype=torch.float32)

    def _reinforce_loss(log_probs: torch.Tensor, rewards: torch.Tensor, gamma: float) -> torch.Tensor:
        g = 0.0
        returns: List[float] = []
        for r in reversed(rewards.tolist()):
            g = float(r) + gamma * g
            returns.insert(0, g)
        r_tensor = torch.tensor(returns, device=rewards.device, dtype=torch.float32)
        r_tensor = (r_tensor - r_tensor.mean()) / (r_tensor.std() + 1e-8)
        return -(log_probs * r_tensor).sum()

    def _evaluate_mean_return(
        env_factory,
        policy: TriagePolicyMLP,
        device: torch.device,
        n_episodes: int,
    ) -> Tuple[float, float]:
        policy.eval()
        totals: List[float] = []
        with torch.no_grad():
            for _ in range(n_episodes):
                env = env_factory()
                obs = env.reset()
                total = 0.0
                done = False
                while not done:
                    vec = encode_patient_observation(obs)
                    x = torch.as_tensor(vec, dtype=torch.float32, device=device).unsqueeze(0)
                    a = int(torch.argmax(policy(x), dim=-1).item())
                    obs = env.step(TriageAction(urgency_level=index_to_urgency(a)))
                    total += float(obs.reward)
                    done = bool(obs.done)
                totals.append(total)
        arr = np.array(totals, dtype=np.float64)
        return float(arr.mean()), float(arr.std())

    def main() -> None:
        parser = argparse.ArgumentParser(
            description="Train triage policy (REINFORCE) on ClinicalTriageEnv",
        )
        parser.add_argument("--task-id", default="task_easy")
        parser.add_argument("--episodes", type=int, default=800)
        parser.add_argument("--batch-episodes", type=int, default=8)
        parser.add_argument("--lr", type=float, default=1e-3)
        parser.add_argument("--gamma", type=float, default=0.99)
        parser.add_argument("--hidden", type=int, default=128)
        parser.add_argument("--save-path", default="triage_policy.pt")
        parser.add_argument("--eval-episodes", type=int, default=5)
        parser.add_argument("--eval-every", type=int, default=100)
        parser.add_argument("--seed", type=int, default=0)
        parser.add_argument("--smoke", action="store_true")
        args = parser.parse_args()

        if args.smoke:
            args.episodes = min(args.episodes, 40)
            args.batch_episodes = min(args.batch_episodes, 4)
            args.eval_episodes = min(args.eval_episodes, 1)
            args.eval_every = min(args.eval_every, 20)

        _set_seed(args.seed)
        device = torch.device("cpu")

        def env_factory() -> ClinicalTriageEnv:
            return ClinicalTriageEnv(task_id=args.task_id)

        policy = TriagePolicyMLP(hidden_dim=args.hidden).to(device)
        opt = torch.optim.Adam(policy.parameters(), lr=args.lr)

        ep = 0
        while ep < args.episodes:
            policy.train()
            opt.zero_grad()
            n_this = min(args.batch_episodes, args.episodes - ep)
            losses: List[torch.Tensor] = []
            for _ in range(n_this):
                env = env_factory()
                lp, rew = _run_episode(env, policy, device)
                losses.append(_reinforce_loss(lp, rew, args.gamma))
                ep += 1
            loss = torch.stack(losses).mean()
            loss.backward()
            opt.step()

            if ep % args.eval_every == 0 or ep >= args.episodes:
                mean_r, std_r = _evaluate_mean_return(env_factory, policy, device, args.eval_episodes)
                print(f"episodes={ep} train_loss={loss.item():.4f} eval_return={mean_r:.3f} ± {std_r:.3f}")

        save_triage_policy(policy, args.save_path)
        mean_r, std_r = _evaluate_mean_return(env_factory, policy, device, args.eval_episodes)
        print(f"Saved {args.save_path} | final eval: mean return={mean_r:.3f} ± {std_r:.3f}")

else:

    class LearnedTriageAgent:  # type: ignore[no-redef]
        def __init__(self, *_a: Any, **_k: Any) -> None:
            raise ImportError(
                "LearnedTriageAgent requires PyTorch. Install: pip install 'clinical-triage-env[rl]'"
            )

        def act(self, *_a: Any, **_k: Any) -> TriageAction:
            raise ImportError(
                "LearnedTriageAgent requires PyTorch. Install: pip install 'clinical-triage-env[rl]'"
            )

    def main() -> None:  # type: ignore[no-redef]
        raise SystemExit(
            "Training requires PyTorch. Install: pip install 'clinical-triage-env[rl]'"
        )


if __name__ == "__main__":
    main()
