# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Clinical Triage Environment (OpenEnv)."""

from __future__ import annotations

from typing import Any

from .client import ClinicalTriageClient
from .models import (
    FEATURE_DIM,
    URGENCY_ACTIONS,
    HealthcareTriageAgent,
    PatientObservation,
    TriageAction,
    TriageReward,
    UrgencyLevel,
    encode_patient_observation,
    index_to_urgency,
    urgency_to_index,
)
from .server.my_env_environment import (
    TASK_REGISTRY,
    ClinicalTriageEnv,
    compute_reward,
)

__all__ = [
    "ClinicalTriageClient",
    "ClinicalTriageEnv",
    "PatientObservation",
    "TriageAction",
    "TriageReward",
    "UrgencyLevel",
    "TASK_REGISTRY",
    "compute_reward",
    "HealthcareTriageAgent",
    "FEATURE_DIM",
    "URGENCY_ACTIONS",
    "encode_patient_observation",
    "index_to_urgency",
    "urgency_to_index",
    "LearnedTriageAgent",
]


def __getattr__(name: str) -> Any:
    if name == "LearnedTriageAgent":
        from .server.my_env_environment import LearnedTriageAgent

        return LearnedTriageAgent
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
