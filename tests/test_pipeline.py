from __future__ import annotations

import copy
import json
from pathlib import Path

from unittest.mock import MagicMock, patch

from main import main as cli_main
from src.models.qwen_model import QwenModel
from src.pipeline import FactForgePipeline


SAMPLE_FILE = (
    Path(__file__).resolve().parents[1]
    / "test_data"
    / "sample_postgres_mongo.json"
)


def test_pipeline_runs_on_sample_data_mock():
    pipeline = FactForgePipeline.from_config(use_mock=True)
    report = pipeline.run(SAMPLE_FILE)

    assert report["status"] == "completed"
    assert report["mode"] == "mock"
    assert report["validation"]["is_valid"] is True
    assert report["independent_sources_count"] == 3
    assert report["summary"]["total_claims"] == 3
    assert report["summary"]["contradicted"] == 1
    assert report["summary"]["partially_supported"] == 2
    assert report["summary"]["retry_queue_count"] == 1
    assert report["retry_queue"][0]["claim_id"] == "CLM-002"
    assert report["retry_queue"][0]["reason"] == "contradiction"


def test_pipeline_halts_on_invalid_data():
    data = json.loads(SAMPLE_FILE.read_text(encoding="utf-8"))
    bad_data = copy.deepcopy(data)
    bad_data["extracted_claims"][0]["source_id"] = "SRC-MISSING"

    pipeline = FactForgePipeline.from_config(use_mock=True)
    report = pipeline.run(bad_data)

    assert report["status"] == "validation_failed"
    assert report["validation"]["is_valid"] is False
    assert report["claims"] == []
    assert report["retry_queue"] == []


def test_cli_writes_json_report(tmp_path, capsys):
    output_file = tmp_path / "report.json"

    exit_code = cli_main([
        "--input", str(SAMPLE_FILE),
        "--output", str(output_file),
        "--mock",
        "--json",
    ])

    assert exit_code == 0
    assert output_file.exists()

    written = json.loads(output_file.read_text(encoding="utf-8"))
    printed = json.loads(capsys.readouterr().out)

    assert written == printed
    assert written["status"] == "completed"
    assert written["summary"]["total_claims"] == 3


def test_qwen_model_cpu_omits_device_map_without_accelerate():
    mock_model = MagicMock()
    mock_tokenizer = MagicMock()

    with patch("src.models.qwen_model.torch.cuda.is_available", return_value=False), \
         patch("src.models.qwen_model.importlib.util.find_spec", return_value=None), \
         patch("src.models.qwen_model.AutoTokenizer.from_pretrained", return_value=mock_tokenizer), \
         patch("src.models.qwen_model.AutoModelForCausalLM.from_pretrained", return_value=mock_model) as mock_from_pretrained:
        QwenModel(model_name="Qwen/Qwen2.5-0.5B-Instruct", load_in_4bit=False)

    _, kwargs = mock_from_pretrained.call_args
    assert "device_map" not in kwargs
    mock_model.eval.assert_called_once()


def test_pipeline_handles_source_value_error_gracefully():
    bad_qwen = MagicMock()
    bad_qwen.generate_json.side_effect = ValueError("Malformed JSON from model")

    pipeline = FactForgePipeline(qwen_model=bad_qwen, mode="test")
    report = pipeline.run(SAMPLE_FILE)

    assert report["status"] == "completed"
    assert report["summary"]["unsupported"] == 3
    assert all(len(claim["evaluation_errors"]) == 3 for claim in report["claims"])


