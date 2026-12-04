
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


def test_system_prompt_enforces_quotation_contract():
    prompt = ClaimVerifier.SYSTEM_PROMPT
    prompt_lower = prompt.lower()

    assert "use only the supplied source evidence" in prompt_lower
    assert "never invent, paraphrase, reconstruct, or combine quotations" in prompt_lower
    assert "supported or contradicted" in prompt_lower
    assert "exact contiguous quotation copied verbatim" in prompt_lower
    assert "insufficient_evidence" in prompt_lower
    assert 'empty string "" for "evidence_quote"' in prompt_lower
    assert "choose insufficient_evidence rather than inventing a quotation" in prompt_lower
    assert '"verdict"' in prompt
    assert '"reasoning"' in prompt
    assert '"evidence_quote"' in prompt


def test_strict_quotation_validation_remains_enforced():
    evidence = (
        "PostgreSQL provides full ACID transactions. "
        "It also supports MVCC concurrency cleanly."
    )

    # Empty evidence_quote with INSUFFICIENT_EVIDENCE succeeds cleanly
    verifier_insufficient = ClaimVerifier(
        MockQwen(
            {
                "verdict": "INSUFFICIENT_EVIDENCE",
                "reasoning": "Does not mention sharding.",
                "evidence_quote": "",
            }
        )
    )
    res_insufficient = verifier_insufficient.verify(
        "PostgreSQL uses MongoDB shards.", evidence
    )
    assert res_insufficient["verdict"] == "INSUFFICIENT_EVIDENCE"
    assert res_insufficient["evidence_quote"] == ""

    # Whitespace/case-normalized verbatim contiguous substring succeeds
    verifier_verbatim = ClaimVerifier(
        MockQwen(
            {
                "verdict": "SUPPORTED",
                "reasoning": "Supported verbatim.",
                "evidence_quote": "postgresql provides   full acid transactions.",
            }
        )
    )
    res_verbatim = verifier_verbatim.verify(
        "PostgreSQL provides full ACID transactions.", evidence
    )
    assert res_verbatim["verdict"] == "SUPPORTED"

    # Paraphrased, combined non-contiguous, or non-verbatim quotes still raise ValueError
    for bad_quote in (
        "PostgreSQL offers complete ACID transaction guarantees.",
        "PostgreSQL provides full ACID transactions. It also supports MVCC.",
        "Non-existent quote",
    ):
        verifier_bad = ClaimVerifier(
            MockQwen(
                {
                    "verdict": "SUPPORTED",
                    "reasoning": "Claim appears supported.",
                    "evidence_quote": bad_quote,
                }
            )
        )
        with pytest.raises(ValueError, match="quotation not found"):
            verifier_bad.verify("PostgreSQL provides ACID transactions.", evidence)

    # Even with INSUFFICIENT_EVIDENCE, non-empty ungrounded text is still rejected
    verifier_bad_insuf = ClaimVerifier(
        MockQwen(
            {
                "verdict": "INSUFFICIENT_EVIDENCE",
                "reasoning": "Not mentioned.",
                "evidence_quote": "No relevant quote in passage.",
            }
        )
    )
    with pytest.raises(ValueError, match="quotation not found"):
        verifier_bad_insuf.verify("PostgreSQL uses shards.", evidence)
