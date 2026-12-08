"""Unit tests for Vision-First RAG pipeline helpers (CPU-only, no model downloads)."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import httpx
import pymupdf
import torch
from PIL import Image

from src.evaluation.benchmark import summarize_benchmark_rows
from src.evaluation.validate_questions import validate_questions
from src.indexing.audit_corpus import audit_corpus
from src.indexing.index_pages import build_per_pdf_metrics, index_pages
from src.indexing.render_pages import render_pdfs
from src.qa.vlm import ask_local_vlm, encode_page_image_data_url
from src.retrieval.retriever import maxsim_score


def _create_sample_pdfs(pdf_dir: Path) -> None:
    pdf_dir.mkdir(parents=True, exist_ok=True)

    # Born-digital PDF with embedded text (2 pages)
    digital = pymupdf.open()
    for page_idx in range(2):
        page = digital.new_page(width=400, height=600)
        page.insert_text((50, 100), f"Annual Report FY2024 Page {page_idx + 1}: Revenue $14,200M")
    digital.save(pdf_dir / "digital_report.pdf")
    digital.close()

    # Scanned-like PDF with zero embedded text (1 page, vector rectangle only)
    scanned = pymupdf.open()
    page = scanned.new_page(width=400, height=600)
    page.draw_rect(pymupdf.Rect(40, 40, 360, 200), color=(0, 0, 0), fill=(0.9, 0.9, 0.9))
    scanned.save(pdf_dir / "scanned_statement.pdf")
    scanned.close()


def test_audit_corpus_counts_digital_and_scanned_pdfs(tmp_path: Path) -> None:
    pdf_dir = tmp_path / "pdfs"
    out_json = tmp_path / "results" / "step2_corpus_audit.json"
    _create_sample_pdfs(pdf_dir)

    report = audit_corpus(pdf_dir=pdf_dir, out_path=out_json)
    assert report["num_pdfs"] == 2
    assert report["total_pages"] == 3
    assert report["digital_pdfs"] == 1
    assert report["scanned_pdfs"] == 1
    assert report["embedded_text_pages"] == 2
    assert report["image_only_pages"] == 1
    assert report["landscape_pages"] == 0
    assert report["estimated_4bit_index_minutes"] >= 0.0
    assert "pdf_title" in report["per_pdf"]["digital_report"]
    assert report["audit_seconds"] >= 0.0
    assert report["started_at"]
    assert out_json.exists()


def test_render_pdfs_detects_scans_and_skips_existing(tmp_path: Path) -> None:
    pdf_dir = tmp_path / "pdfs"
    out_dir = tmp_path / "pages"
    _create_sample_pdfs(pdf_dir)

    pages = render_pdfs(pdf_dir=pdf_dir, out_dir=out_dir, dpi=72, skip_existing=False)
    assert len(pages) == 3

    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["num_pdfs"] == 2
    assert manifest["num_pages"] == 3
    assert manifest["started_at"]
    assert manifest["sec_per_page"] is not None
    assert manifest["png_disk_mb"] >= 0.0
    assert manifest["per_pdf"]["digital_report"]["is_scanned_pdf"] is False
    assert manifest["per_pdf"]["digital_report"]["embedded_text_pages"] == 2
    assert manifest["per_pdf"]["scanned_statement"]["is_scanned_pdf"] is True
    assert manifest["per_pdf"]["scanned_statement"]["image_only_pages"] == 1

    # Re-run with skip_existing=True and verify existing PNGs are reused
    render_pdfs(pdf_dir=pdf_dir, out_dir=out_dir, dpi=72, skip_existing=True)
    manifest2 = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest2["per_pdf"]["digital_report"]["skipped_existing_pages"] == 2
    assert manifest2["per_pdf"]["scanned_statement"]["skipped_existing_pages"] == 1


def test_maxsim_score_ranks_matching_page_first() -> None:
    query = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32)
    doc_match = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.2, 0.2]], dtype=torch.float16)
    doc_weak = torch.tensor([[0.5, 0.0], [0.5, 0.0]], dtype=torch.float16)

    scores = maxsim_score(query, [doc_weak, doc_match])
    assert scores[1] > scores[0]
    assert round(scores[1], 4) == 2.0


def test_build_per_pdf_metrics_and_resume_checkpoint(tmp_path: Path, monkeypatch) -> None:
    pdf_dir = tmp_path / "pdfs"
    pages_dir = tmp_path / "pages"
    out_dir = tmp_path / "index" / "mock_run"
    _create_sample_pdfs(pdf_dir)
    render_pdfs(pdf_dir=pdf_dir, out_dir=pages_dir, dpi=72)

    class DummyBatch(dict):
        def to(self, _device):
            return self

    class DummyProcessor:
        def process_images(self, images):
            return DummyBatch(count=len(images))

    class DummyModel:
        def __call__(self, count: int):
            return [torch.ones((8, 4), dtype=torch.float32) for _ in range(count)]

    calls: list[int] = []

    def fake_load_retriever(_family, _quant, _override):
        calls.append(1)
        return DummyModel(), DummyProcessor(), torch.device("cpu")

    monkeypatch.setattr("src.indexing.index_pages.load_retriever", fake_load_retriever)

    # First pass indexes 2 pages
    m1 = index_pages(
        manifest_path=pages_dir / "manifest.json",
        out_dir=out_dir,
        model_family="colqwen2",
        quant="cpu",
        batch_size=1,
        max_pages=2,
        resume=False,
        checkpoint_every=1,
    )
    assert m1["pages_indexed"] == 2
    assert m1["total_vectors"] == 16
    assert m1["per_pdf"]["digital_report"]["pages_indexed"] == 2

    # Resume pass indexes the remaining 3rd page without duplicating the first 2
    m2 = index_pages(
        manifest_path=pages_dir / "manifest.json",
        out_dir=out_dir,
        model_family="colqwen2",
        quant="cpu",
        batch_size=1,
        max_pages=None,
        resume=True,
        checkpoint_every=1,
    )
    assert m2["pages_indexed"] == 3
    assert m2["total_vectors"] == 24
    assert m2["started_at"]
    assert m2["completed_at"]
    assert m2["total_wall_seconds"] >= 0.0
    assert set(m2["per_pdf"].keys()) == {"digital_report", "scanned_statement"}

    saved = torch.load(out_dir / "embeddings.pt", map_location="cpu", weights_only=False)
    assert len(saved["pages"]) == 3
    assert len({p["page_id"] for p in saved["pages"]}) == 3

    direct = build_per_pdf_metrics(saved["pages"], saved["embeddings"], {"digital_report": 12.0})
    assert direct["digital_report"]["index_minutes"] == 0.2
    assert direct["digital_report"]["avg_vectors_per_page"] == 8.0


def test_summarize_benchmark_rows_computes_refusal_rate() -> None:
    rows = [
        {
            "id": "Q01",
            "category": "digital_prose",
            "is_out_of_scope": False,
            "hit_at_1": 1,
            "hit_at_3": 1,
            "hit_at_5": 1,
            "recall_at_k": 1.0,
            "mrr": 1.0,
            "retrieval_seconds": 0.5,
            "vlm_seconds": 4.0,
            "vlm_answer": "$14,200M",
        },
        {
            "id": "Q21",
            "category": "out_of_scope",
            "is_out_of_scope": True,
            "hit_at_1": None,
            "hit_at_3": None,
            "hit_at_5": None,
            "recall_at_k": None,
            "mrr": None,
            "retrieval_seconds": 0.5,
            "vlm_seconds": 2.0,
            "vlm_answer": "NOT_COVERED",
        },
        {
            "id": "Q22",
            "category": "out_of_scope",
            "is_out_of_scope": True,
            "hit_at_1": None,
            "hit_at_3": None,
            "hit_at_5": None,
            "recall_at_k": None,
            "mrr": None,
            "retrieval_seconds": 0.5,
            "vlm_seconds": 2.0,
            "vlm_answer": "Probably $50B",
        },
    ]

    summary = summarize_benchmark_rows(
        rows,
        run_name="colqwen2_4bit",
        model_id="vidore/colqwen2-v1.0",
        quant="4bit",
    )
    assert summary["answerable_questions"] == 1
    assert summary["out_of_scope_questions"] == 2
    assert summary["hit_at_1"] == 1.0
    assert summary["out_of_scope_refusal_rate"] == 0.5
    assert summary["avg_vlm_seconds"] == 2.667
    assert summary["avg_end_to_end_seconds"] == 3.167
    assert summary["by_category"]["digital_prose"]["hit_at_1"] == 1.0
    assert summary["by_category"]["out_of_scope"]["out_of_scope_refusal_rate"] == 0.5


def test_validate_questions_accepts_valid_and_rejects_bad_page_id(tmp_path: Path) -> None:
    import pytest

    pdf_dir = tmp_path / "pdfs"
    pages_dir = tmp_path / "pages"
    _create_sample_pdfs(pdf_dir)
    render_pdfs(pdf_dir=pdf_dir, out_dir=pages_dir, dpi=72)
    manifest_path = pages_dir / "manifest.json"

    valid_q = [
        {
            "id": "Q01",
            "category": "digital_prose",
            "question": "What was revenue?",
            "expected_page_ids": ["digital_report::p1"],
            "expected_answer": "$14,200M",
        },
        {
            "id": "Q21",
            "category": "out_of_scope",
            "question": "What will revenue be in FY2030?",
            "expected_page_ids": [],
            "expected_answer": "NOT_COVERED",
        },
    ]
    q_path = tmp_path / "questions.json"
    q_path.write_text(json.dumps(valid_q), encoding="utf-8")
    out_json = tmp_path / "results" / "val.json"
    report = validate_questions(q_path, manifest_path, out_path=out_json)
    assert report["total_questions"] == 2
    assert report["answerable_questions"] == 1
    assert report["out_of_scope_questions"] == 1
    assert out_json.exists()

    bad_q = [
        {
            "id": "Q01",
            "category": "digital_prose",
            "question": "Bad page ref",
            "expected_page_ids": ["digital_report::p99"],
            "expected_answer": "None",
        }
    ]
    q_path.write_text(json.dumps(bad_q), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown page_id"):
        validate_questions(q_path, manifest_path)


def test_encode_page_image_data_url_resizes_to_jpeg_and_supports_raw_png(tmp_path: Path) -> None:
    img_path = tmp_path / "page_0001.png"
    Image.new("RGB", (1200, 1600), color=(240, 240, 240)).save(img_path, format="PNG")

    resized_url = encode_page_image_data_url(img_path, max_image_side=768)
    assert resized_url.startswith("data:image/jpeg;base64,")
    resized_bytes = base64.b64decode(resized_url.split(",", 1)[1])
    with Image.open(io.BytesIO(resized_bytes)) as resized_img:
        assert resized_img.size == (576, 768)

    raw_url = encode_page_image_data_url(img_path, max_image_side=0)
    assert raw_url.startswith("data:image/png;base64,")
    raw_bytes = base64.b64decode(raw_url.split(",", 1)[1])
    with Image.open(io.BytesIO(raw_bytes)) as raw_img:
        assert raw_img.size == (1200, 1600)


def test_ask_local_vlm_sends_resized_images_to_ollama(tmp_path: Path, monkeypatch) -> None:
    img_path = tmp_path / "page_0001.png"
    Image.new("RGB", (1200, 1600), color=(255, 255, 255)).save(img_path, format="PNG")

    captured: dict = {}

    class DummyResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {"choices": [{"message": {"content": "  $1,093 million  "}}]}

    def fake_post(self, url: str, *, json: dict):  # noqa: A002
        captured["url"] = url
        captured["json"] = json
        return DummyResponse()

    monkeypatch.setattr(httpx.Client, "post", fake_post)

    hits = [{"filename": "report.pdf", "page_num": 1, "image_path": str(img_path)}]
    answer, latency_s = ask_local_vlm(
        "What is cash?", hits, vlm_model="qwen2.5vl:3b", max_image_side=768
    )

    assert answer == "$1,093 million"
    assert latency_s >= 0.0
    user_parts = captured["json"]["messages"][1]["content"]
    assert user_parts[1]["type"] == "image_url"
    assert user_parts[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
