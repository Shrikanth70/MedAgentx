"""Regression tests for defects listed in docs/PONYTAIL_VERDICT.md (each was reproduced before fixing)."""
from unittest.mock import patch

from src.multimodal.ingestion import MedicalImageIngestion
from src.multimodal.vision_engine import PluggableVisionEngine, QwenVLMModel
from src.orchestrator.router import RouterDecision
from src.orchestrator.system import MedAgentXSystem


def test_missing_image_path_is_rejected_not_accepted():
    """A path that does not exist must fail the quality gate (fail closed)."""
    qa = MedicalImageIngestion().validate_image_quality("C:/definitely/not/here.png")
    assert qa.is_acceptable is False
    assert any("not found" in r.lower() for r in qa.rejection_reasons)


def test_default_vlm_timeouts_are_30_seconds():
    assert QwenVLMModel().timeout_seconds == 30.0
    assert PluggableVisionEngine().timeout_seconds == 30.0


def test_query_patient_tracks_confidence_delta_between_iterations():
    """query_patient used to pass delta_c=0.0 on every iteration, disabling saturation stops."""
    system = MedAgentXSystem()
    seen = []

    def fake_route(**kwargs):
        seen.append(kwargs["delta_c"])
        action = "QUERY_REWRITE_RE_RETRIEVE" if len(seen) < 3 else "STOP_MAX_ITERATIONS"
        return RouterDecision(action=action, reason="test")

    values = iter([0.50, 0.70, 0.72])
    with patch.object(system.router, "route_explainable", side_effect=fake_route), \
         patch("src.orchestrator.system.ConfidenceCalculator.calculate_composite_confidence",
               side_effect=lambda **kw: next(values)), \
         patch("src.orchestrator.system.settings.MAX_RETRIEVAL_ITERATIONS", 5):
        system.query_patient("65yo male with chest pain, BP 120/80, HR 90, SpO2 96%. What is the treatment?")
    assert seen[0] == 0.0
    assert seen[1] == 0.2
    assert seen[2] == 0.02
