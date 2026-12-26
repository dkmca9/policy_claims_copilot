from pathlib import Path

from langchain_core.documents import Document

from policy_copilot.ingestion import ingest_pdf


SAMPLE_PDF = Path(__file__).resolve().parents[1] / "data" / "policies" / "sample_health_policy.pdf"


def test_ingest_pdf_returns_chunks_with_policy_metadata():
    chunks = ingest_pdf(SAMPLE_PDF, "test-policy", "Test Policy")

    assert chunks
    assert all(len(chunk.page_content.strip()) > 30 for chunk in chunks)

    for chunk in chunks:
        assert chunk.metadata["policy_id"] == "test-policy"
        assert chunk.metadata["policy_name"] == "Test Policy"
        assert chunk.metadata["source_file"] == "sample_health_policy.pdf"
        assert chunk.metadata["page_number"] >= 1


def test_ingest_pdf_converts_zero_based_page_to_page_number(monkeypatch):
    import policy_copilot.ingestion as ingestion

    class FakeLoader:
        def __init__(self, pdf_path):
            self.pdf_path = pdf_path

        def load(self):
            return [
                Document(
                    page_content="This is meaningful policy text for the loader test.",
                    metadata={"page": 0},
                ),
                Document(
                    page_content="This is another meaningful policy clause for the loader test.",
                    metadata={"page": 2},
                ),
            ]

    monkeypatch.setattr(ingestion, "PyPDFLoader", FakeLoader)

    chunks = ingestion.ingest_pdf("policy.pdf", "policy-1", "Policy One")

    assert [chunk.metadata["page_number"] for chunk in chunks] == [1, 3]
    assert all(chunk.metadata["start_index"] >= 0 for chunk in chunks)
