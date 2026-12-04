
from pathlib import Path

from src.data.research_loader import ResearchDataLoader


def test_load_research_json():

    loader = ResearchDataLoader()

    project_root = Path(__file__).resolve().parents[1]

    sample_file = (
        project_root
        / "test_data"
        / "sample_postgres_mongo.json"
    )

    data = loader.load(sample_file)

    assert isinstance(data, dict)
    assert "original_query" in data
    assert "sources" in data
    assert "extracted_claims" in data
    assert "sub_questions" in data

    print("Research JSON loaded successfully!")
    print("Original query:", data["original_query"])
    print("Sources:", len(data["sources"]))
    print("Claims:", len(data["extracted_claims"]))
