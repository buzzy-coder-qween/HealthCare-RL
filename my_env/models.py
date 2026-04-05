# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
Data models for the Clinical Triage Environment.

A healthcare reinforcement learning environment for patient triage scenarios.
"""

from openenv.core.env_server.types import Action, Observation
from pydantic import Field


# Clinical Triage Models
class TriageAction(Action):
    """Action for clinical triage - urgency level assessment."""

    urgency_level: str = Field(..., description="Predicted urgency level: 'low', 'medium', or 'high'")


class PatientObservation(Observation):
    """Observation from clinical triage environment."""

    patient_id: str = Field(default="", description="Patient identifier")
    symptoms: list = Field(default_factory=list, description="List of patient symptoms")
    vitals: dict = Field(default_factory=dict, description="Patient vital signs")
    age: int = Field(default=0, description="Patient age")
    gender: str = Field(default="", description="Patient gender")
    chief_complaint: str = Field(default="", description="Chief complaint")
    step_count: int = Field(default=0, description="Current step in episode")
    total_patients: int = Field(default=0, description="Total patients in this task")


class TriageReward:
    """Reward structure for triage actions."""

    def __init__(self, value: float):
        self.value = value
