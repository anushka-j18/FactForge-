
import pytest

from src.verification.claim_verifier import ClaimVerifier


class MockQwen:

    def __init__(self, response):
        self.response = response

    def generate_json(self, system_prompt, user_prompt):
        return self.response


def test_supported_claim():

    mock = MockQwen({
        "verdict": "SUPPORTED",
        "reasoning": "The evidence directly supports the claim.",
        "evidence_quote": "PostgreSQL supports ACID transactions."
    })

    verifier = ClaimVerifier(mock)

    result = verifier.verify(
        "PostgreSQL supports ACID transactions.",
        "PostgreSQL supports ACID transactions."
    )

    assert result["verdict"] == "SUPPORTED"
    assert result["status"] == "completed"


def test_contradicted_claim():

    mock = MockQwen({
        "verdict": "CONTRADICTED",
        "reasoning": "The evidence explicitly denies the claim.",
        "evidence_quote": "PostgreSQL does not support ACID transactions."
    })

    verifier = ClaimVerifier(mock)

    result = verifier.verify(
        "PostgreSQL supports ACID transactions.",
        "PostgreSQL does not support ACID transactions."
    )

    assert result["verdict"] == "CONTRADICTED"


def test_insufficient_evidence():

    mock = MockQwen({
        "verdict": "INSUFFICIENT_EVIDENCE",
        "reasoning": "The evidence does not establish transaction support.",
        "evidence_quote": "PostgreSQL is a relational database."
    })

    verifier = ClaimVerifier(mock)

    result = verifier.verify(
        "PostgreSQL supports a particular transaction feature.",
        "PostgreSQL is a relational database."
    )

    assert result["verdict"] == "INSUFFICIENT_EVIDENCE"


def test_empty_evidence():

    verifier = ClaimVerifier(MockQwen({}))

    result = verifier.verify(
        "PostgreSQL supports ACID transactions.",
        ""
    )

    assert result["verdict"] == "INSUFFICIENT_EVIDENCE"


def test_invalid_verdict():

    mock = MockQwen({
        "verdict": "MAYBE",
        "reasoning": "Unclear.",
        "evidence_quote": ""
    })

    verifier = ClaimVerifier(mock)

    with pytest.raises(ValueError):
        verifier.verify("Some claim", "Some evidence")


def test_fabricated_evidence_quote():

    mock = MockQwen({
        "verdict": "SUPPORTED",
        "reasoning": "The evidence supports the claim.",
        "evidence_quote": "This sentence does not exist in the source."
    })

    verifier = ClaimVerifier(mock)

    with pytest.raises(ValueError):
        verifier.verify(
            "PostgreSQL supports ACID transactions.",
            "PostgreSQL supports database transactions."
        )


def test_empty_claim():

    verifier = ClaimVerifier(MockQwen({}))

    with pytest.raises(ValueError):
        verifier.verify("", "Some evidence")
