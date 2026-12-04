"""Focused regression tests for QwenModel.generate_json root-object parsing."""

from __future__ import annotations

import pytest

from src.models.qwen_model import QwenModel


class _DummyHFModel:
    def eval(self) -> None:
        return None


class _DummyTokenizer:
    eos_token_id = 0


def _make_qwen_with_output(raw_response: str) -> QwenModel:
    qwen = QwenModel(model=_DummyHFModel(), tokenizer=_DummyTokenizer())
    qwen.generate_text = lambda system_prompt, user_prompt, max_new_tokens=None: raw_response  # type: ignore[method-assign]
    return qwen


def test_generate_json_complete_valid_object() -> None:
    qwen = _make_qwen_with_output(
        '{"verdict": "SUPPORTED", "reasoning": "Matches evidence.", "evidence_quote": "PostgreSQL provides ACID."}'
    )
    parsed = qwen.generate_json("sys", "user")
    assert parsed == {
        "verdict": "SUPPORTED",
        "reasoning": "Matches evidence.",
        "evidence_quote": "PostgreSQL provides ACID.",
    }


def test_generate_json_markdown_code_fence() -> None:
    fenced_json = (
        "```json\n"
        "{\n"
        '  "executive_summary": "All claims supported.",\n'
        '  "sub_question_reports": []\n'
        "}\n"
        "```"
    )
    qwen = _make_qwen_with_output(fenced_json)
    parsed = qwen.generate_json("sys", "user")
    assert parsed == {
        "executive_summary": "All claims supported.",
        "sub_question_reports": [],
    }

    plain_fenced = '```\n{"verdict": "CONTRADICTED", "evidence_quote": "abc"}\n```'
    qwen_plain = _make_qwen_with_output(plain_fenced)
    assert qwen_plain.generate_json("sys", "user") == {
        "verdict": "CONTRADICTED",
        "evidence_quote": "abc",
    }


def test_generate_json_harmless_surrounding_text() -> None:
    raw = (
        "Here is the verified output JSON:\n"
        '{"verdict": "SUPPORTED", "reasoning": "Clean match.", "evidence_quote": "verbatim text"}\n'
        "Please let me know if anything else is needed."
    )
    qwen = _make_qwen_with_output(raw)
    parsed = qwen.generate_json("sys", "user")
    assert parsed == {
        "verdict": "SUPPORTED",
        "reasoning": "Clean match.",
        "evidence_quote": "verbatim text",
    }

    fenced_with_preamble = (
        "Sure, here is your JSON report:\n"
        "```json\n"
        '{"executive_summary": "Done", "cited_source_ids": ["SRC-001"]}\n'
        "```\n"
        "End of output."
    )
    qwen_fenced = _make_qwen_with_output(fenced_with_preamble)
    assert qwen_fenced.generate_json("sys", "user") == {
        "executive_summary": "Done",
        "cited_source_ids": ["SRC-001"],
    }


def test_generate_json_valid_nested_structure_returns_outer_object() -> None:
    nested = (
        "Result:\n"
        "{\n"
        '  "executive_summary": "PostgreSQL leads for relational ACID; MongoDB for flexible shards.",\n'
        '  "sub_question_reports": [\n'
        "    {\n"
        '      "sub_question_id": "SUB-001",\n'
        '      "summary": "Both support transactions.",\n'
        '      "cited_source_ids": ["SRC-001"]\n'
        "    }\n"
        "  ],\n"
        '  "cited_source_ids": ["SRC-001"]\n'
        "}\n"
        "Completed."
    )
    qwen = _make_qwen_with_output(nested)
    parsed = qwen.generate_json("sys", "user")
    assert "executive_summary" in parsed
    assert "sub_question_reports" in parsed
    assert parsed["sub_question_reports"][0]["sub_question_id"] == "SUB-001"
    assert parsed["cited_source_ids"] == ["SRC-001"]


def test_generate_json_incomplete_outer_with_complete_nested_child_raises() -> None:
    # Regression case: outer synthesis JSON truncated after emitting a complete child object.
    # Previously decoder.raw_decode scanned onward and wrongly returned the inner dict.
    incomplete_outer = (
        "{\n"
        '  "executive_summary": "Summary text",\n'
        '  "sub_question_reports": [\n'
        "    {\n"
        '      "sub_question_id": "SUB-001",\n'
        '      "summary": "This nested child dict is syntactically complete.",\n'
        '      "cited_source_ids": ["SRC-001"]\n'
        "    }\n"
        "  ],\n"
        '  "limitations": ['
    )
    qwen = _make_qwen_with_output(incomplete_outer)
    with pytest.raises(ValueError, match="valid JSON"):
        qwen.generate_json("sys", "user")

    # Same failure mode preceded by preamble text must still reject the incomplete root object.
    prefixed_incomplete = f"Output JSON:\n{incomplete_outer}"
    qwen_prefixed = _make_qwen_with_output(prefixed_incomplete)
    with pytest.raises(ValueError, match="valid JSON"):
        qwen_prefixed.generate_json("sys", "user")


def test_generate_json_truncated_outputs_raise() -> None:
    for truncated in (
        '{"verdict": "SUPPORTED", "reasoning": "Postgres is',
        '```json\n{"verdict": "SUPPORTED", "nested": {"ok": true',
        "{",
        "",
    ):
        qwen = _make_qwen_with_output(truncated)
        with pytest.raises(ValueError, match="valid JSON"):
            qwen.generate_json("sys", "user")


def test_generate_json_malformed_and_non_object_outputs_raise() -> None:
    for non_json in (
        "I cannot verify this claim based on the text.",
        '{"verdict": "SUPPORTED" "reasoning": "missing comma", "child": {"a": 1}}',
    ):
        qwen = _make_qwen_with_output(non_json)
        with pytest.raises(ValueError, match="valid JSON"):
            qwen.generate_json("sys", "user")

    for non_object in (
        '[{"sub_question_id": "SUB-001"}]',
        '[{"sub_question_id": "SUB-001"}, {"sub_question_id": ',
        '"just a string"',
        "42",
    ):
        qwen_non_obj = _make_qwen_with_output(non_object)
        with pytest.raises(ValueError, match="JSON object"):
            qwen_non_obj.generate_json("sys", "user")
