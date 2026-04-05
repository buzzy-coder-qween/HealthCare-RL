# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
Clinical Triage Environment Implementation.

A healthcare reinforcement learning environment for patient triage scenarios.
"""

from uuid import uuid4

from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import State

try:
    from ..models import PatientObservation, TriageAction, TriageReward
    from ..tasks import TASK_REGISTRY, compute_reward
except ImportError:
    from models import PatientObservation, TriageAction, TriageReward
    from tasks import TASK_REGISTRY, compute_reward


class ClinicalTriageEnv(Environment):
    """
    Clinical Triage Environment for healthcare RL.

    An environment that simulates patient triage scenarios where agents
    must assess patient urgency levels based on symptoms and vitals.
    """

    SUPPORTS_CONCURRENT_SESSIONS: bool = True

    def __init__(self, task_id='task_easy'):
        """Initialize the clinical triage environment."""
        self.task = TASK_REGISTRY[task_id]
        self.state_data = {}
        self.history = []
        self._state = State(episode_id=str(uuid4()), step_count=0)

    def reset(self) -> PatientObservation:
        """Reset the environment and generate a new scenario."""
        self.state_data = self.task.generate_scenario()
        self.history = []
        self._state = State(episode_id=str(uuid4()), step_count=0)

        return self._make_observation()

    def step(self, action: TriageAction) -> PatientObservation:  # type: ignore[override]
        """Execute a triage action and return the next observation."""
        reward = compute_reward(action.urgency_level, self.state_data['expected'])

        self.history.append({
            'action': action.urgency_level,
            'expected': self.state_data['expected'],
            'reward': reward
        })

        self._state.step_count += 1
        done = len(self.history) >= self.task.total_patients

        if done:
            # Return final observation with done=True and final score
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
                reward=final_score,  # Use final cumulative score
                metadata={"final_score": final_score, "history": self.history}
            )
        else:
            # Generate next patient scenario
            self.state_data = self.task.generate_scenario()
            obs = self._make_observation()
            obs.reward = reward  # Set reward for this step
            return obs

    def _make_observation(self) -> PatientObservation:
        """Create a PatientObservation from current state."""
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
        """Get the current environment state."""
        return self._state

    def get_task_state(self) -> dict:
        """Get detailed task state information."""
        return {
            'step': len(self.history),
            'history': self.history,
            'task': self.task.task_id,
            'episode_id': self._state.episode_id,
            'step_count': self._state.step_count
        }
