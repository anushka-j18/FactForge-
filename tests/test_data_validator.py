
import copy
import json
from pathlib import Path

from src.data.research_loader import ResearchDataLoader
from src.data.data_validator import ResearchDataValidator


def load_sample_data():

    project_root = Path(__file__).resolve().parents[1]

    sample_file = (
        project_root
        / "test_data"
        / "sample_postgres_mongo.json"
    )

    loader = ResearchDataLoader()

    return loader.load(sample_file)


def test_valid_research_data():

    data = load_sample_data()

    validator = ResearchDataValidator()
    result = validator.validate(data)

    print("\nValidation result:")
    print(json.dumps(result, indent=4))

    assert result["is_valid"] is True
    assert result["summary"]["total_claims"] == 3
    assert result["summary"]["total_sources"] == 3


def test_missing_source_reference():

    data = copy.deepcopy(load_sample_data())

    data["extracted_claims"][0]["source_id"] = "SRC-999"

    validator = ResearchDataValidator()
    result = validator.validate(data)

    assert result["is_valid"] is False
    assert any(
        "unknown source_id" in error
        for error in result["errors"]
    )


def test_invalid_exact_quote():

    data = copy.deepcopy(load_sample_data())

    data["extracted_claims"][0]["exact_quote"] = (
        "This quotation does not exist in the source."
    )

    validator = ResearchDataValidator()
    result = validator.validate(data)

    assert result["is_valid"] is False
    assert any(
        "exact_quote not found" in error
        for error in result["errors"]
    )


def test_duplicate_claim_id():

    data = copy.deepcopy(load_sample_data())

    data["extracted_claims"][1]["claim_id"] = (
        data["extracted_claims"][0]["claim_id"]
    )

    validator = ResearchDataValidator()
    result = validator.validate(data)

    assert result["is_valid"] is False
    assert any(
        "Duplicate claim_id" in error
        for error in result["errors"]
    )


def test_missing_claim_field():

    data = copy.deepcopy(load_sample_data())

    del data["extracted_claims"][0]["claim_text"]

    validator = ResearchDataValidator()
    result = validator.validate(data)

    assert result["is_valid"] is False
    assert any(
        "claim_text" in error
        for error in result["errors"]
    )


def test_unknown_subquestion():

    data = copy.deepcopy(load_sample_data())

    data["extracted_claims"][0]["sub_question_id"] = "SUB-999"

    validator = ResearchDataValidator()
    result = validator.validate(data)

    assert result["is_valid"] is False
    assert any(
        "unknown sub_question_id" in error
        for error in result["errors"]
    )
