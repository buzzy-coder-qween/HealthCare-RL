# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
Task definitions for Clinical Triage Environment.
"""

from typing import Dict, Any


class TriageTask:
    """Represents a clinical triage task scenario."""

    def __init__(self, task_id: str, total_patients: int, difficulty: str):
        self.task_id = task_id
        self.total_patients = total_patients
        self.difficulty = difficulty

    def generate_scenario(self) -> Dict[str, Any]:
        """Generate a patient triage scenario."""
        import random

        # Define realistic symptom sets for different urgency levels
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
                ['unconscious', 'no pulse', 'severe bleeding'],
                ['severe allergic reaction', 'swelling', 'difficulty breathing']
            ]
        }

        # Define realistic vital signs ranges
        vital_ranges = {
            'low': {
                'temp': (97.0, 99.0),  # Normal temperature
                'bp_systolic': (100, 130),
                'bp_diastolic': (60, 85),
                'heart_rate': (60, 90),
                'resp_rate': (12, 20)
            },
            'medium': {
                'temp': (99.0, 102.0),  # Elevated temperature
                'bp_systolic': (130, 160),
                'bp_diastolic': (85, 100),
                'heart_rate': (90, 120),
                'resp_rate': (20, 30)
            },
            'high': {
                'temp': (102.0, 106.0),  # High fever
                'bp_systolic': (160, 200),  # High blood pressure
                'bp_diastolic': (100, 120),
                'heart_rate': (120, 160),  # Tachycardia
                'resp_rate': (30, 50)  # Tachypnea
            }
        }

        # Randomly select expected urgency level
        expected_urgency = random.choice(['low', 'medium', 'high'])

        # Get appropriate symptoms and vitals for the urgency level
        symptoms = random.choice(symptom_sets[expected_urgency])
        vitals_range = vital_ranges[expected_urgency]

        # Generate realistic vital signs within the range
        vitals = {
            'temperature': round(random.uniform(*vitals_range['temp']), 1),
            'blood_pressure': f"{random.randint(*vitals_range['bp_systolic'])}/{random.randint(*vitals_range['bp_diastolic'])}",
            'heart_rate': random.randint(*vitals_range['heart_rate']),
            'respiratory_rate': random.randint(*vitals_range['resp_rate']),
            'oxygen_saturation': random.randint(95, 100) if expected_urgency != 'high' else random.randint(85, 95)
        }

        return {
            'patient_id': f'patient_{random.randint(1000, 9999)}',
            'symptoms': symptoms,
            'vitals': vitals,
            'expected': expected_urgency,
            'age': random.randint(18, 90),
            'gender': random.choice(['M', 'F']),
            'chief_complaint': random.choice([
                'Chest pain', 'Shortness of breath', 'Abdominal pain',
                'Headache', 'Fever', 'Injury', 'Nausea', 'Dizziness'
            ])
        }


# Task registry
TASK_REGISTRY = {
    'task_easy': TriageTask('task_easy', 10, 'easy'),
    'task_medium': TriageTask('task_medium', 20, 'medium'),
    'task_hard': TriageTask('task_hard', 30, 'hard'),
}


def compute_reward(predicted_urgency: str, expected_urgency: str) -> float:
    """
    Compute reward based on triage accuracy.

    Args:
        predicted_urgency: The urgency level predicted by the agent
        expected_urgency: The expected urgency level

    Returns:
        Reward value (higher is better)
    """
    urgency_levels = {'low': 1, 'medium': 2, 'high': 3}

    if predicted_urgency == expected_urgency:
        return 1.0  # Perfect match
    elif abs(urgency_levels.get(predicted_urgency, 0) - urgency_levels.get(expected_urgency, 0)) == 1:
        return 0.5  # Close match
    else:
        return -0.5  # Poor match