# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
Data models, observation encoding for RL, and rule-based triage agent.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

import numpy as np
from openenv.core.env_server.types import Action, Observation
from pydantic import Field

UrgencyLevel = Literal["low", "medium", "high", "emergency"]


class TriageAction(Action):
    """Action for clinical triage - urgency level assessment."""

    urgency_level: UrgencyLevel = Field(
        ...,
        description="Predicted urgency: 'low', 'medium', 'high', or 'emergency'",
    )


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


# --- Observation encoding (numpy; for learned policies) ---

URGENCY_ACTIONS: Tuple[str, ...] = ("low", "medium", "high", "emergency")
FEATURE_DIM: int = 40
_SYM_BUCKETS: int = 22
_CHIEF_BUCKETS: int = 8


def urgency_to_index(level: str) -> int:
    try:
        return URGENCY_ACTIONS.index(level)
    except ValueError:
        return 0


def index_to_urgency(idx: int) -> str:
    idx = int(idx) % len(URGENCY_ACTIONS)
    return URGENCY_ACTIONS[idx]


def _enc_parse_blood_pressure(bp: Any) -> Tuple[Optional[float], Optional[float]]:
    if bp is None:
        return None, None
    if isinstance(bp, (list, tuple)) and len(bp) >= 2:
        try:
            return float(bp[0]), float(bp[1])
        except (TypeError, ValueError):
            return None, None
    if not isinstance(bp, str):
        return None, None
    m = re.match(r"^\s*(\d+)\s*/\s*(\d+)\s*$", bp.strip())
    if not m:
        return None, None
    return float(m.group(1)), float(m.group(2))


def _enc_bucket(text: str, n: int) -> int:
    h = hashlib.md5(text.lower().strip().encode(), usedforsecurity=False).hexdigest()
    return int(h[:8], 16) % n


def _enc_bag_features(strings: List[str], n_buckets: int) -> np.ndarray:
    v = np.zeros(n_buckets, dtype=np.float64)
    for s in strings:
        if not s:
            continue
        v[_enc_bucket(str(s), n_buckets)] += 1.0
    norm = np.linalg.norm(v)
    if norm > 1e-8:
        v /= norm
    return v.astype(np.float32)


def encode_patient_observation(
    observation: Union[PatientObservation, Dict[str, Any]],
    *,
    dtype: np.dtype = np.float32,
) -> np.ndarray:
    if isinstance(observation, dict):
        symptoms = list(observation.get("symptoms") or [])
        vitals = dict(observation.get("vitals") or {})
        age = float(observation.get("age") or 0)
        gender = str(observation.get("gender") or "")
        chief = str(observation.get("chief_complaint") or "")
        step_count = float(observation.get("step_count") or 0)
        total_patients = float(observation.get("total_patients") or 1)
    else:
        symptoms = list(observation.symptoms or [])
        vitals = dict(observation.vitals or {})
        age = float(observation.age or 0)
        gender = str(observation.gender or "")
        chief = str(observation.chief_complaint or "")
        step_count = float(observation.step_count or 0)
        total_patients = float(observation.total_patients or 1)

    temp = vitals.get("temperature") or vitals.get("temp")
    try:
        temp_f = float(temp) if temp is not None else 98.6
    except (TypeError, ValueError):
        temp_f = 98.6

    try:
        hr = float(vitals.get("heart_rate") or vitals.get("hr") or 80.0)
    except (TypeError, ValueError):
        hr = 80.0

    try:
        rr = float(vitals.get("respiratory_rate") or vitals.get("resp_rate") or 16.0)
    except (TypeError, ValueError):
        rr = 16.0

    try:
        spo2 = float(vitals.get("oxygen_saturation") or vitals.get("spo2") or 98.0)
    except (TypeError, ValueError):
        spo2 = 98.0

    sys_bp, dia_bp = _enc_parse_blood_pressure(vitals.get("blood_pressure") or vitals.get("bp"))
    if sys_bp is None:
        sys_bp = 120.0
    if dia_bp is None:
        dia_bp = 80.0

    g = 0.5
    if gender.upper().startswith("M"):
        g = 0.0
    elif gender.upper().startswith("F"):
        g = 1.0

    step_ratio = step_count / max(total_patients, 1.0)

    scalars = np.array(
        [
            np.clip(age / 100.0, 0.0, 1.5),
            g,
            np.clip(step_ratio, 0.0, 2.0),
            np.clip(total_patients / 40.0, 0.0, 2.0),
            np.clip((temp_f - 98.6) / 6.0, -2.0, 2.0),
            np.clip((hr - 85.0) / 45.0, -2.0, 2.5),
            np.clip((rr - 18.0) / 18.0, -2.0, 2.5),
            np.clip((spo2 - 96.0) / 12.0, -2.5, 1.0),
            np.clip((sys_bp - 125.0) / 55.0, -2.0, 2.5),
            np.clip((dia_bp - 80.0) / 35.0, -2.0, 2.5),
        ],
        dtype=np.float32,
    )

    sym = _enc_bag_features(symptoms, _SYM_BUCKETS)
    chf = _enc_bag_features([chief] if chief else [], _CHIEF_BUCKETS)
    vec = np.concatenate([scalars, sym, chf], axis=0)
    assert vec.shape[0] == FEATURE_DIM, (vec.shape[0], FEATURE_DIM)
    return vec.astype(dtype, copy=False)


# --- Rule-based triage agent ---

def _rule_parse_blood_pressure(bp: Any) -> Tuple[Optional[int], Optional[int]]:
    if bp is None:
        return None, None
    if isinstance(bp, (list, tuple)) and len(bp) >= 2:
        try:
            return int(bp[0]), int(bp[1])
        except (TypeError, ValueError):
            return None, None
    if not isinstance(bp, str):
        return None, None
    m = re.match(r"^\s*(\d+)\s*/\s*(\d+)\s*$", bp.strip())
    if not m:
        return None, None
    return int(m.group(1)), int(m.group(2))


def _rule_float_or_none(x: Any) -> Optional[float]:
    if x is None:
        return None
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _rule_int_or_none(x: Any) -> Optional[int]:
    if x is None:
        return None
    try:
        return int(round(float(x)))
    except (TypeError, ValueError):
        return None


def _rule_norm_text(*parts: str) -> str:
    return " ".join(p.lower() for p in parts if p)


class HealthcareTriageAgent:
    """Baseline policy: scores vitals and text, outputs an urgency level."""

    _EMERGENCY_TERMS = (
        "unconscious", "no pulse", "not breathing", "non-responsive",
        "unresponsive", "cardiac arrest", "gasping", "cyanosis",
        "severe bleeding", "hemorrhage", "anaphylaxis", "stridor",
        "stroke", "facial droop", "slurred speech", "seizing", "seizure",
    )
    _HIGH_TERMS = (
        "severe chest pain", "crushing chest", "difficulty breathing",
        "severe shortness of breath", "confusion", "severe headache",
        "severe allergic", "swelling throat", "altered mental status",
    )
    _MEDIUM_TERMS = (
        "chest pain", "shortness of breath", "fever", "vomiting",
        "abdominal pain", "dizziness", "nausea", "wheezing",
    )

    def __init__(self, conservative_episode_bias: bool = True):
        self.conservative_episode_bias = conservative_episode_bias

    def predict_urgency(
        self,
        symptoms: List[str],
        vitals: Dict[str, Any],
        age: int,
        gender: str,
        chief_complaint: str,
        step_count: int = 0,
        total_patients: int = 0,
    ) -> UrgencyLevel:
        text = _rule_norm_text(chief_complaint, " ".join(symptoms))
        score = self._vitals_score(vitals)
        score += self._text_severity_score(text)
        score += self._age_modifier(age, vitals)
        if self.conservative_episode_bias and total_patients > 0:
            progress = min(step_count / float(total_patients), 2.0)
            score += 0.15 * progress

        if score >= 8.0:
            return "emergency"
        if score >= 5.5:
            return "high"
        if score >= 3.0:
            return "medium"
        return "low"

    def act(self, observation: PatientObservation) -> TriageAction:
        level = self.predict_urgency(
            symptoms=list(observation.symptoms or []),
            vitals=dict(observation.vitals or {}),
            age=int(observation.age or 0),
            gender=str(observation.gender or ""),
            chief_complaint=str(observation.chief_complaint or ""),
            step_count=int(observation.step_count or 0),
            total_patients=int(observation.total_patients or 0),
        )
        return TriageAction(urgency_level=level)

    def analyze(
        self,
        observation: Union[PatientObservation, Dict[str, Any]],
    ) -> Dict[str, Any]:
        if isinstance(observation, dict):
            symptoms = list(observation.get("symptoms") or [])
            vitals = dict(observation.get("vitals") or {})
            age = int(observation.get("age") or 0)
            gender = str(observation.get("gender") or "")
            chief = str(observation.get("chief_complaint") or "")
            step_count = int(observation.get("step_count") or 0)
            total_patients = int(observation.get("total_patients") or 0)
        else:
            symptoms = list(observation.symptoms or [])
            vitals = dict(observation.vitals or {})
            age = int(observation.age or 0)
            gender = str(observation.gender or "")
            chief = str(observation.chief_complaint or "")
            step_count = int(observation.step_count or 0)
            total_patients = int(observation.total_patients or 0)

        urgency = self.predict_urgency(
            symptoms, vitals, age, gender, chief, step_count, total_patients,
        )
        return {
            "urgency_level": urgency,
            "inputs": {
                "symptoms": symptoms,
                "vitals": vitals,
                "age": age,
                "gender": gender,
                "chief_complaint": chief,
                "step_count": step_count,
                "total_patients": total_patients,
            },
        }

    def _text_severity_score(self, text: str) -> float:
        s = 0.0
        for term in self._EMERGENCY_TERMS:
            if term in text:
                s = max(s, 5.0)
        for term in self._HIGH_TERMS:
            if term in text:
                s = max(s, 3.5)
        for term in self._MEDIUM_TERMS:
            if term in text:
                s = max(s, 2.0)
        return s

    def _vitals_score(self, vitals: Dict[str, Any]) -> float:
        s = 0.0
        temp = _rule_float_or_none(vitals.get("temperature") or vitals.get("temp"))
        if temp is not None:
            if temp >= 105:
                s += 4.0
            elif temp >= 102:
                s += 2.0
            elif temp >= 100.4:
                s += 1.0

        spo2 = _rule_int_or_none(vitals.get("oxygen_saturation") or vitals.get("spo2"))
        if spo2 is not None:
            if spo2 < 88:
                s += 4.5
            elif spo2 < 92:
                s += 2.5
            elif spo2 < 95:
                s += 1.0

        hr = _rule_int_or_none(vitals.get("heart_rate") or vitals.get("hr"))
        if hr is not None:
            if hr >= 160 or hr <= 45:
                s += 3.0
            elif hr >= 120 or hr <= 50:
                s += 1.5

        rr = _rule_int_or_none(vitals.get("respiratory_rate") or vitals.get("resp_rate"))
        if rr is not None:
            if rr >= 40 or rr < 8:
                s += 3.0
            elif rr >= 30:
                s += 1.5

        sys_bp, dia_bp = _rule_parse_blood_pressure(vitals.get("blood_pressure") or vitals.get("bp"))
        if sys_bp is not None:
            if sys_bp >= 200 or sys_bp < 80:
                s += 2.5
            elif sys_bp >= 160:
                s += 1.5
        if dia_bp is not None and dia_bp >= 120:
            s += 2.0

        return s

    def _age_modifier(self, age: int, vitals: Dict[str, Any]) -> float:
        if age <= 0:
            return 0.0
        m = 0.0
        if age >= 75:
            m += 0.5
            temp = _rule_float_or_none(vitals.get("temperature") or vitals.get("temp"))
            if temp is not None and temp >= 100.0:
                m += 0.5
        if age < 5:
            m += 0.5
            spo2 = _rule_int_or_none(vitals.get("oxygen_saturation") or vitals.get("spo2"))
            if spo2 is not None and spo2 < 95:
                m += 1.0
        return m
