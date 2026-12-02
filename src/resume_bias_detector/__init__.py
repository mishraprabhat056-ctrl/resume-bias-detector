"""Resume Bias Detector & Anonymizer.

Detects demographic bias cues (gender, age, ethnicity, religion, family status,
disability) in resumes and job descriptions, anonymizes PII, and produces
diversity-risk reports.
"""

from .anonymizer import AnonymizationResult, Redaction, anonymize
from .detector import AnalysisResult, Finding, analyze

__version__ = "1.0.0"
__all__ = [
    "anonymize",
    "analyze",
    "AnonymizationResult",
    "AnalysisResult",
    "Redaction",
    "Finding",
]
