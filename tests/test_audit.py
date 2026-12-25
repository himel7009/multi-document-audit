import json
import types

import pytest
from google.genai import errors
from pypdf import PdfWriter
from streamlit.testing.v1 import AppTest

import pipeline
from conftest import ROOT
from ingest import ingest_document, split_long_paragraph
from store import get_collection, get_pages_by_source


class FakeGemini:
    """Answers each call with the next reply. An exception is raised instead."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.prompts = []
        self.models = self

    def generate_content(self, model, contents, config=None):
        self.prompts.append(contents)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return types.SimpleNamespace(text=reply, usage_metadata=None)


@pytest.fixture
def gemini(monkeypatch):
    def use(*replies):
        fake = FakeGemini(*replies)
        monkeypatch.setattr(pipeline, "_genai_client", fake)
        return fake

    return use


@pytest.fixture
def contracts():
    for name in ("vendor_contract_a.txt", "vendor_contract_b.txt"):
        ingest_document(ROOT / "data" / name)


def api_error(code):
    return errors.APIError(code, {"error": {"code": code, "message": "nope", "status": "X"}})


def test_a_shorter_new_version_replaces_the_old_one(tmp_path):
    doc = tmp_path / "policy.txt"
    doc.write_text("\n\n".join(f"Old rule {i}. " + "x " * 200 for i in range(5)))
    assert ingest_document(doc) > 1
    doc.write_text("New rule.")
    assert ingest_document(doc) == 1
    assert get_collection().get()["documents"] == ["New rule."]


def test_same_name_with_another_extension_is_another_document(tmp_path):
    (tmp_path / "report.txt").write_text("Text version.")
    (tmp_path / "report.md").write_text("Other version.")
    ingest_document(tmp_path / "report.txt")
    ingest_document(tmp_path / "report.md")
    assert set(get_pages_by_source()) == {"report.txt", "report.md"}


def test_documents_without_text_are_explained(tmp_path):
    scan = tmp_path / "scan.pdf"
    writer = PdfWriter()
    writer.add_blank_page(200, 200)
    writer.write(scan)
    with pytest.raises(ValueError, match="no text to read"):
        ingest_document(scan)
    (tmp_path / "broken.pdf").write_bytes(b"not a pdf")
    with pytest.raises(ValueError, match="could not be read"):
        ingest_document(tmp_path / "broken.pdf")


def test_long_paragraphs_split_between_sentences_and_keep_every_word():
    text = " ".join(f"Clause {i} says the supplier shall deliver on time." for i in range(60))
    parts = split_long_paragraph(text, 500)
    assert " ".join(parts) == text
    assert all(len(p) <= 500 and p.endswith(".") for p in parts)
    assert split_long_paragraph("a" * 1200, 500) == ["a" * 500, "a" * 500, "a" * 200]


def test_answer_is_scoped_and_scored(gemini, contracts):
    fake = gemini("Thirty days [1].", '{"faithfulness_score": 0.9, "unsupported_claims": []}')
    result = pipeline.answer_question("What is the cure period?", sources=["vendor_contract_a.txt"])
    assert result["answer"] == "Thirty days [1]."
    assert result["faithfulness_score"] == 0.9
    assert {m["source"] for m in result["metadatas"]} == {"vendor_contract_a.txt"}
    assert "vendor_contract_b" not in fake.prompts[0]
    assert json.loads(pipeline.LOG_PATH.read_text())["faithfulness_score"] == 0.9


@pytest.mark.parametrize("judge", [api_error(500), "not json", "[]", None, '{"faithfulness_score": null}'])
def test_answer_survives_a_failed_check(gemini, contracts, judge):
    gemini("Thirty days [1].", judge)
    result = pipeline.answer_question("What is the cure period?")
    assert result["answer"] and result["faithfulness_score"] is None


def test_problems_are_explained(gemini, contracts):
    with pytest.raises(RuntimeError, match="No Gemini API key"):
        pipeline.answer_question("Anything?")
    gemini(api_error(429))
    with pytest.raises(RuntimeError, match="usage limit"):
        pipeline.answer_question("Anything?")
    fake = gemini("unused")
    with pytest.raises(RuntimeError, match="No ingested document is named typo.txt"):
        pipeline.answer_question("Anything?", sources=["typo.txt"])
    assert not fake.prompts


def test_page(contracts):
    page = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    assert not page.exception
    page.text_input[0].set_value("What is the cure period?")
    page.checkbox[0].check()
    page.button[0].click().run()
    assert "Choose at least one document" in page.error[0].value
    page.checkbox[0].uncheck()
    page.button[0].click().run()
    assert not page.exception
    assert "No Gemini API key" in page.error[0].value
