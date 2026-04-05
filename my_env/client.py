# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Clinical Triage Environment Client."""

from typing import Dict

from openenv.core import EnvClient
from openenv.core.client_types import StepResult
from openenv.core.env_server.types import State

from .models import PatientObservation, TriageAction



class ClinicalTriageClient(
    EnvClient[TriageAction, PatientObservation, State]
):
    """
    Client for the Clinical Triage Environment.

    Connects to a clinical triage environment server for healthcare RL training.

    Example:
        >>> with ClinicalTriageClient(base_url="http://localhost:8000") as client:
        ...     result = client.reset()
        ...     print(f"Patient: {result.observation.patient_id}")
        ...
        ...     result = client.step(TriageAction(urgency_level="high"))
        ...     print(f"Reward: {result.reward}")
    """

    def _step_payload(self, action: TriageAction) -> Dict:
        """
        Convert TriageAction to JSON payload for step message.

        Args:
            action: TriageAction instance

        Returns:
            Dictionary representation suitable for JSON encoding
        """
        return {
            "urgency_level": action.urgency_level,
        }

    def _parse_result(self, payload: Dict) -> StepResult[PatientObservation]:
        """
        Parse server response into StepResult[PatientObservation].

        Args:
            payload: JSON response data from server

        Returns:
            StepResult with PatientObservation
        """
        obs_data = payload.get("observation", {})
        observation = PatientObservation(
            patient_id=obs_data.get("patient_id", ""),
            symptoms=obs_data.get("symptoms", []),
            vitals=obs_data.get("vitals", {}),
            age=obs_data.get("age", 0),
            gender=obs_data.get("gender", ""),
            chief_complaint=obs_data.get("chief_complaint", ""),
            step_count=obs_data.get("step_count", 0),
            total_patients=obs_data.get("total_patients", 0),
            done=payload.get("done", False),
            reward=payload.get("reward", 0.0),
            metadata=obs_data.get("metadata", {}),
        )

        return StepResult(
            observation=observation,
            reward=payload.get("reward", 0.0),
            done=payload.get("done", False),
        )

    def _parse_state(self, payload: Dict) -> State:
        """
        Parse server response into State object.

        Args:
            payload: JSON response from state request

        Returns:
            State object with episode_id and step_count
        """
        return State(
            episode_id=payload.get("episode_id"),
            step_count=payload.get("step_count", 0),
        )
