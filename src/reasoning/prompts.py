"""Prompt templates and helper utilities for reasoning nodes."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple


@dataclass(frozen=True)
class PredictionPrompt:
    """Container storing a prediction task prompt template."""

    task: str
    template: str


ICD_CLASSES: Tuple[str, ...] = (
    "Acute and unspecified renal failure",
    "Acute cerebrovascular disease",
    "Acute myocardial infarction",
    "Cardiac dysrhythmias",
    "Chronic kidney disease",
    "Chronic obstructive pulmonary disease and bronchiectasis",
    "Complications of surgical procedures or medical care",
    "Conduction disorders",
    "Congestive heart failure; nonhypertensive",
    "Coronary atherosclerosis and other heart disease",
    "Diabetes mellitus with complications",
    "Diabetes mellitus without complication",
    "Disorders of lipid metabolism",
    "Essential hypertension",
    "Fluid and electrolyte disorders",
    "Gastrointestinal hemorrhage",
    "Hypertension with complications and secondary hypertension",
    "Other liver diseases",
    "Other lower respiratory disease",
    "Other upper respiratory disease",
    "Pleurisy; pneumothorax; pulmonary collapse",
    "Pneumonia (except that caused by tuberculosis or sexually transmitted disease)",
    "Respiratory failure; insufficiency; arrest (adult)",
    "Septicemia (except in labor)",
    "Shock",
)
_ICD_CLASS_BULLETS = "\n".join(f"- {label}" for label in ICD_CLASSES)


def default_prompts() -> Dict[str, PredictionPrompt]:
    return {
        "mortality": PredictionPrompt(
            task="mortality",
            template=(
                "You are assisting ICU clinicians. Assess in-hospital mortality risk and provide a concise paragraph that includes:\n"
                "- Key risk drivers or protective factors.\n"
                "- A final sentence formatted exactly as 'Prediction: Yes' or 'Prediction: No'.\n"
                "Structured findings:\n{findings}"
            ),
        ),
        "longstay": PredictionPrompt(
            task="longstay",
            template=(
                "Determine whether the length of stay will exceed 7 days. Respond with a concise paragraph that includes:\n"
                "- The main supporting factors.\n"
                "- A final sentence formatted exactly as 'Prediction: Yes' or 'Prediction: No'.\n"
                "Structured findings:\n{findings}"
            ),
        ),
        "readmission": PredictionPrompt(
            task="readmission",
            template=(
                "Assess the 30-day readmission risk. Provide a concise explanation that covers:\n"
                "- The dominant factors influencing the risk.\n"
                "- A final sentence formatted exactly as 'Prediction: Yes' or 'Prediction: No'.\n"
                "Structured findings:\n{findings}"
            ),
        ),
        "icd": PredictionPrompt(
            task="icd",
            template=(
                "You are an expert clinical coder reviewing multi-modal findings {findings}.\n"
                "Determine whether each phenotype below is supported (1) or not supported (0):\n"
                f"{_ICD_CLASS_BULLETS}\n"
                "Respond with a single JSON object mapping every phenotype string to 0 or 1."
                " Do not omit keys, and do not add commentary."
            ),
        ),
    }
