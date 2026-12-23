from pathlib import Path
import runpy
import shutil

import pytest

from multirag.extract import chunks, table_markdown, extract_pdf
from multirag.index import HashEmbedding, build_index, load_index, retrieve
from multirag.answer import answer_question


def test_chunks_and_table():
    assert chunks("a b c d e", 3, 1) == ["a b c", "c d e"]
    with pytest.raises(ValueError):
        chunks("a", 2, 2)
    assert "| --- | --- |" in table_markdown([["Name", "Value"], ["A", 4]])


def test_embedding_is_stable_and_normalized():
    model = HashEmbedding()
    v = model.get_text_embedding("north revenue")
    assert v == model.get_query_embedding("north revenue")
    assert sum(x*x for x in v) == pytest.approx(1)


@pytest.fixture
def sample_pdf(tmp_path):
    script = Path(__file__).resolve().parents[1] / "examples" / "make_sample.py"
    # Run the generator in a temporary directory without changing example output.
    local = tmp_path / "make_sample.py"
    shutil.copy(script, local)
    runpy.run_path(str(local), run_name="__main__")
    return tmp_path / "output" / "sales.pdf"


def test_full_pipeline(sample_pdf, tmp_path):
    records = extract_pdf(sample_pdf, tmp_path / "renders")
    assert {r["kind"] for r in records} == {"text", "table", "image"}
    assert Path(next(r["image"] for r in records if r["kind"] == "image")).exists()
    store = tmp_path / "store"
    build_index([sample_pdf], store)
    index = load_index(store)
    hits = retrieve(index, "North region revenue", 3)
    assert hits and all(h["page"] == 1 for h in hits)
    result = answer_question(index, "North revenue")
    assert result["sources"] and "extractive" in result["answer"]
    with pytest.raises(ValueError):
        build_index([sample_pdf], store)
    with pytest.raises(ValueError):
        retrieve(index, "question", 0)


def test_vision_receives_page_images(sample_pdf, tmp_path):
    class FakeVision:
        def answer(self, question, hits, image_paths):
            assert hits and image_paths
            assert all(Path(p).exists() for p in image_paths)
            return "Chart answer [1]"
    index = build_index([sample_pdf], tmp_path / "store")
    assert answer_question(index, "chart units", vision=FakeVision())["answer"] == "Chart answer [1]"
