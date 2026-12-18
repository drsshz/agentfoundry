from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from uuid import uuid4

import pytest
from qdrant_client import QdrantClient, models

from agentfoundry.inference.ollama import OllamaClient
from agentfoundry.rag import (
    ANALYSIS_TOO_LARGE,
    COLLECTION,
    INSUFFICIENT,
    ask,
    ask_with_citations,
    cited_answer,
    collection_ready,
    delete_document,
    estimate_tokens,
    ingest_pdf,
    list_documents,
    pack_passages,
    recommendation_count,
    recommendation_schema,
    reconstruct_pages,
    render_recommendations,
)
from agentfoundry.settings import Settings


def test_page_chunks_and_embedding_prefixes(tmp_path: Path) -> None:
    settings = Settings(rag_chunk_size=5, rag_chunk_overlap=2, embedding_dimensions=2)
    path = tmp_path / "demo.pdf"
    path.write_bytes(b"sample")
    with (
        closing(QdrantClient(":memory:")) as db,
        OllamaClient(settings) as client,
        patch("agentfoundry.rag.PdfReader") as reader,
        patch.object(client, "embed_many", return_value=[[1, 0], [0, 1]]) as batch,
        patch.object(client, "embed", return_value=[0, 1]) as embed,
        patch.object(client, "chat") as chat,
    ):
        blank, page = Mock(), Mock()
        blank.extract_text.return_value = ""
        page.extract_text.return_value = "abcdefgh"
        reader.return_value.__enter__.return_value.pages = [blank, page]
        result = ingest_pdf(path, settings, db, client)
        assert "2 chunks" in result
        assert ingest_pdf(path, settings, db, client).startswith("Already indexed")
        assert db.count(COLLECTION, exact=True).count == 2
        batch.assert_called_once_with(["search_document: abcde", "search_document: defgh"])
        chat.return_value.message.content = "defgh [1]"
        result = ask("Which letters?", settings, db, client)
        embed.assert_called_once_with("search_query: Which letters?")
        assert chat.call_args.kwargs["format"] is None
        assert "[1] Document identity:" in chat.call_args.args[0]
        assert "defgh" in chat.call_args.args[0]
        assert result == "defgh [1]\n\nSources\n[1] demo.pdf, page 2"


@pytest.mark.parametrize("size,distance", [(2, models.Distance.COSINE), (768, models.Distance.DOT)])
def test_incompatible_collection_is_preserved(size: int, distance: models.Distance) -> None:
    with closing(QdrantClient(":memory:")) as db:
        params = models.VectorParams(size=size, distance=distance)
        db.create_collection(COLLECTION, vectors_config=params)
        with pytest.raises(ValueError, match="cosine"):
            collection_ready(db, 768, create=True)
        assert db.get_collection(COLLECTION).config.params.vectors == params


def test_citations_are_limited_to_included_evidence() -> None:
    hits = [
        models.ScoredPoint(
            id=page,
            version=1,
            score=1.0,
            payload={"document_name": "demo.pdf", "page": page, "text": "café"},
        )
        for page in (1, 2)
    ]
    text, sources = pack_passages(hits, budget=23)
    assert text.startswith("\n[1] Document identity: unavailable;")
    assert "café" in text
    assert sources == {"1": "demo.pdf, page 1"}
    assert cited_answer("café [1]", sources) == ("café [1]", ["[1] demo.pdf, page 1"])
    both_sources = {"1": "demo.pdf, page 1", "2": "demo.pdf, page 2"}
    assert cited_answer(
        "Recommended roles [Combination of Passages 1 and 2]", both_sources
    ) == (
        "Recommended roles [1] [2]",
        ["[1] demo.pdf, page 1", "[2] demo.pdf, page 2"],
    )
    assert cited_answer("This is supported [Passage 1].", sources) == (
        "This is supported [1].",
        ["[1] demo.pdf, page 1"],
    )
    preserved, citations = cited_answer("A useful recommendation [Passage 9].", sources)
    assert "A useful recommendation" in preserved
    assert "Insufficient" not in preserved
    assert "unverified citation omitted" in preserved
    assert citations == []
    assert cited_answer("INSUFFICIENT", sources) == (INSUFFICIENT, [])


def test_recommendation_schema_has_dynamic_count_and_valid_citation_ids() -> None:
    assert recommendation_count("based on my cv suggest top 3 roles") == 3
    assert recommendation_count("suggest the top three roles") == 3
    assert recommendation_count("recommend 2 suitable positions") == 2
    assert recommendation_count("summarize the top 3 skills") is None
    schema = recommendation_schema(3, {"1": "cv.pdf, page 1", "2": "cv.pdf, page 2"})
    recommendations = schema["properties"]["recommendations"]
    assert recommendations["minItems"] == 3
    assert recommendations["maxItems"] == 3
    citation_ids = recommendations["items"]["properties"]["citation_ids"]
    assert citation_ids["items"]["enum"] == [1, 2]


def test_structured_recommendations_validate_count_titles_and_citations() -> None:
    sources = {"1": "cv.pdf, page 1", "2": "cv.pdf, page 2"}
    content = (
        '{"recommendations":['
        '{"role":"Data Engineer","reasoning":"Built data systems.","citation_ids":[1]},'
        '{"role":"ML Engineer","reasoning":"Delivered ML systems.","citation_ids":[2]}'
        ']}'
    )
    answer, citations = render_recommendations(content, 2, sources)
    assert answer == (
        "1. Data Engineer: Built data systems. [1]\n"
        "2. ML Engineer: Delivered ML systems. [2]"
    )
    assert citations == ["[1] cv.pdf, page 1", "[2] cv.pdf, page 2"]
    with pytest.raises(ValueError, match="invalid structured"):
        render_recommendations("not json", 2, sources)
    duplicate = content.replace('"role":"ML Engineer"', '"role":" data engineer "')
    with pytest.raises(ValueError, match="duplicate"):
        render_recommendations(duplicate, 2, sources)
    invalid_citation = content.replace('"citation_ids":[2]', '"citation_ids":[9]')
    with pytest.raises(ValueError, match="citation IDs"):
        render_recommendations(invalid_citation, 2, sources)
    with pytest.raises(ValueError, match="wrong number"):
        render_recommendations(content, 3, sources)
    extra = (
        content[:-2]
        + ',{"role":"DevOps Engineer","reasoning":"Operated services.",'
        + '"citation_ids":[1]}]}'
    )
    with pytest.raises(ValueError, match="wrong number"):
        render_recommendations(extra, 2, sources)


def test_full_document_pages_are_ordered_deduplicated_and_scoped() -> None:
    cv_id, other_id = "a" * 64, "b" * 64
    with closing(QdrantClient(":memory:")) as db:
        db.create_collection(
            COLLECTION,
            vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE),
        )
        db.upsert(
            COLLECTION,
            points=[
                models.PointStruct(
                    id=str(uuid4()),
                    vector=[1, 0] if doc == cv_id else [0, 1],
                    payload={
                        "document_id": doc,
                        "document_name": "cv.pdf" if doc == cv_id else "other.pdf",
                        "page": page,
                        "chunk_index": index,
                        "text": text,
                    },
                )
                for doc, page, index, text in [
                    (cv_id, 1, 1, "defghi"),
                    (cv_id, 1, 0, "abcdefgh"),
                    (cv_id, 2, 0, "experience"),
                    (other_id, 1, 0, "unrelated"),
                ]
            ],
            wait=True,
        )
        assert list_documents(db) == [
            {
                "document_id": cv_id,
                "document_name": "cv.pdf",
                "page_count": 2,
                "chunk_count": 3,
            },
            {
                "document_id": other_id,
                "document_name": "other.pdf",
                "page_count": 1,
                "chunk_count": 1,
            },
        ]
        assert reconstruct_pages(db, [cv_id]) == [
            (cv_id, "cv.pdf", 1, "abcdefghi"),
            (cv_id, "cv.pdf", 2, "experience"),
        ]
        delete_document(db, other_id)
        assert [item["document_id"] for item in list_documents(db)] == [cv_id]


def test_document_analysis_uses_full_scoped_context_and_4096_budget() -> None:
    settings = Settings(embedding_dimensions=2)
    with closing(QdrantClient(":memory:")) as db, OllamaClient(settings) as client:
        db.create_collection(
            COLLECTION,
            vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE),
        )
        db.upsert(
            COLLECTION,
            points=[
                models.PointStruct(
                    id=str(uuid4()),
                    vector=[1, 0],
                    payload={
                        "document_id": "cv-id",
                        "document_name": "resume.pdf",
                        "page": 1,
                        "chunk_index": 0,
                        "text": "Python, SQL, and cloud data platform delivery.",
                    },
                ),
                models.PointStruct(
                    id=str(uuid4()),
                    vector=[1, 0],
                    payload={
                        "document_id": "cv-id",
                        "document_name": "resume.pdf",
                        "page": 2,
                        "chunk_index": 0,
                        "text": "Led machine learning projects and mentored engineers.",
                    },
                ),
                models.PointStruct(
                    id=str(uuid4()),
                    vector=[1, 0],
                    payload={
                        "document_id": "other-id",
                        "document_name": "other.pdf",
                        "page": 1,
                        "chunk_index": 0,
                        "text": "Wrong document.",
                    },
                ),
            ],
            wait=True,
        )
        with (
            patch.object(client, "embed", return_value=[1, 0]) as embed,
            patch.object(client, "chat") as chat,
        ):
            chat.return_value.message.content = (
                "Data engineer [1] and ML lead [2] are suitable."
            )
            answer, citations = ask_with_citations(
                "Based on my CV, recommend suitable positions.",
                settings,
                db,
                client,
                document_ids=["cv-id"],
            )
        assert "ML lead" in answer
        assert citations == ["[1] resume.pdf, page 1", "[2] resume.pdf, page 2"]
        assert chat.call_args.kwargs["context_tokens"] == 4096
        assert chat.call_args.kwargs["max_generation_tokens"] == 640
        assert "strongest overall fit" in chat.call_args.kwargs["system"]
        assert "Led machine learning projects" in chat.call_args.args[0]
        assert "Wrong document" not in chat.call_args.args[0]
        assert embed.call_args.args[0].startswith("search_query: ")


def test_default_all_documents_uses_one_full_cv_analysis_call() -> None:
    settings = Settings(embedding_dimensions=2)
    chat = Mock()
    chat.embed.return_value = [1, 0]
    chat.chat.return_value = SimpleNamespace(
        message=SimpleNamespace(
            content=(
                '{"recommendations":['
                '{"role":"Data Engineer","reasoning":"Delivered data platforms.",'
                '"citation_ids":[1,2]},'
                '{"role":"ML Engineer","reasoning":"Built ML systems.",'
                '"citation_ids":[2,3]},'
                '{"role":"Engineering Manager","reasoning":"Led engineering teams.",'
                '"citation_ids":[1,3]}'
                ']}'
            )
        ),
        load_duration=100_000_000,
        prompt_eval_count=2400,
        prompt_eval_duration=1_000_000_000,
        eval_count=90,
        eval_duration=3_000_000_000,
        total_duration=1_000_000_000,
    )
    with closing(QdrantClient(":memory:")) as db:
        db.create_collection(
            COLLECTION,
            vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE),
        )
        db.upsert(
            COLLECTION,
            points=[
                models.PointStruct(
                    id=str(uuid4()),
                    vector=[1, 0],
                    payload={
                        "document_id": "cv-id",
                        "document_name": "resume.pdf",
                        "page": page,
                        "chunk_index": 0,
                        "text": "Professional skills and experience " * 24,
                    },
                )
                for page in (1, 2, 3)
            ],
            wait=True,
        )
        answer, citations = ask_with_citations(
            "based on my cv suggest top 3 roles",
            settings,
            db,
            chat,
            document_ids=(),
        )

    assert chat.chat.call_count == 1
    assert "Professional skills and experience" in chat.chat.call_args.args[0]
    assert chat.chat.call_args.kwargs["context_tokens"] == 4096
    assert chat.chat.call_args.kwargs["max_generation_tokens"] == 640
    output_schema = chat.chat.call_args.kwargs["format"]
    output_array = output_schema["properties"]["recommendations"]
    assert output_array["minItems"] == 3
    assert output_array["maxItems"] == 3
    assert output_array["items"]["properties"]["citation_ids"]["items"]["enum"] == [
        1,
        2,
        3,
    ]
    system = chat.chat.call_args.kwargs["system"]
    assert "one unified evidence-based" in system
    assert "same document identity" in system
    assert "one continuous document" in system
    assert "When the response schema provides citation_ids" in system
    recommendations = [
        line for line in answer.splitlines() if line.partition(".")[0].isdigit()
    ]
    assert len(recommendations) == 3
    assert len({line.partition(".")[2].strip() for line in recommendations}) == 3
    assert citations == [
        "[1] resume.pdf, page 1",
        "[2] resume.pdf, page 2",
        "[3] resume.pdf, page 3",
    ]


def test_hierarchical_analysis_summarizes_three_large_pages_with_page_citations() -> None:
    settings = Settings(
        embedding_dimensions=2,
        rag_analysis_context_tokens=4096,
        rag_analysis_max_generation_tokens=640,
    )
    chat = Mock()
    chat.embed.return_value = [1, 0]
    chat.chat.side_effect = [
        *[
            SimpleNamespace(
                message=SimpleNamespace(content=f"Evidence from page {page}.")
            )
            for page in (1, 2, 3)
        ],
        SimpleNamespace(
            message=SimpleNamespace(
                content=(
                    '{"recommendations":['
                    '{"role":"ML Engineer","reasoning":"Delivered ML.","citation_ids":[1]},'
                    '{"role":"Data Engineer","reasoning":"Built data systems.","citation_ids":[2]},'
                    '{"role":"Engineering Manager","reasoning":"Led teams.","citation_ids":[3]}'
                    ']}'
                )
            ),
            load_duration=100_000_000,
            prompt_eval_count=700,
            prompt_eval_duration=1_000_000_000,
            eval_count=80,
            eval_duration=2_000_000_000,
            total_duration=1_000_000_000,
        ),
    ]
    with closing(QdrantClient(":memory:")) as db:
        db.create_collection(
            COLLECTION,
            vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE),
        )
        db.upsert(
            COLLECTION,
            points=[
                models.PointStruct(
                    id=str(uuid4()),
                    vector=[1, 0],
                    payload={
                        "document_id": "resume-id",
                        "document_name": "resume.pdf",
                        "page": page,
                        "chunk_index": 0,
                        "text": "Resume experience and technical skills. " * (size // 40),
                    },
                )
                for page, size in enumerate((10500, 10500, 10500), start=1)
            ],
            wait=True,
        )
        answer, citations = ask_with_citations(
            "Recommend three suitable roles.",
            settings,
            db,
            chat,
            document_ids=["resume-id"],
        )
        assert len(chat.chat.call_args_list) == 4
        for call in chat.chat.call_args_list[:3]:
            assert call.kwargs["context_tokens"] == 4096
            assert call.kwargs["max_generation_tokens"] == 192
            prompt = call.args[0] + call.kwargs["system"]
            assert estimate_tokens(prompt) + 192 + 128 <= 4096
    assert citations == [
        "[1] resume.pdf, page 1",
        "[2] resume.pdf, page 2",
        "[3] resume.pdf, page 3",
    ]
    assert "Data Engineer: Built data systems. [2]" in answer
    assert all(
        "Document identity: resume-id" in call.args[0]
        for call in chat.chat.call_args_list[:3]
    )
    assert "Do not make recommendations" in chat.chat.call_args_list[0].kwargs["system"]
    final_args, final_kwargs = chat.chat.call_args_list[-1]
    assert "same document identity" in final_kwargs["system"]
    final_prompt = final_args[0]
    assert final_prompt.count("Document identity: resume-id") == 3
    assert "[3] Document identity: resume-id" in final_prompt


def test_hierarchical_analysis_reports_budget_limit_without_faking_insufficient() -> None:
    settings = Settings(
        embedding_dimensions=2,
        rag_analysis_context_tokens=4096,
        rag_analysis_max_generation_tokens=640,
    )
    chat = Mock()
    chat.embed.return_value = [1, 0]
    with closing(QdrantClient(":memory:")) as db:
        db.create_collection(
            COLLECTION,
            vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE),
        )
        db.upsert(
            COLLECTION,
            points=[
                models.PointStruct(
                    id=str(uuid4()),
                    vector=[1, 0],
                    payload={
                        "document_id": "large-id",
                        "document_name": "large.pdf",
                        "page": page,
                        "chunk_index": 0,
                        "text": "x" * 4000,
                    },
                )
                for page in range(1, 10)
            ],
            wait=True,
        )

        answer, citations = ask_with_citations(
            "Summarize this document.",
            settings,
            db,
            chat,
            document_ids=["large-id"],
        )

    assert answer == ANALYSIS_TOO_LARGE
    assert answer != INSUFFICIENT
    assert citations == []
    chat.chat.assert_not_called()
