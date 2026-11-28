"""Unified tests for batch search orchestration and its CLI surface.

One suite covers ``SearchPipeline`` and ``RagCLI.search_dataset``: dataset
validation, question-id preservation, output layout, ``k=0``, degenerate
questions, per-question error isolation, progress toggling and controlled
failures. All cases share one tiny real index built once per module.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from src.cli import RagCLI
from src.config import DEFAULT_INDEX_DIR
from src.indexing.store import IndexStore, LoadedIndex
from src.models import MinimalSource, RagDataset, StudentSearchResults
from src.pipeline import SearchPipeline
from src.retrieval import Retriever
from src.utils.io import read_text, write_json

QUESTION_IDS = ("id-answered", "id-unanswered")
QUESTIONS = ("alpha", "beta")


@pytest.fixture(scope="module")
def index_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Build one tiny real index shared by every test in this module."""
    root = tmp_path_factory.mktemp("dataset")
    corpus = root / "corpus"
    corpus.mkdir()
    (corpus / "alpha.py").write_text(
        "def alpha():\n    return 1\n",
        encoding="utf-8",
    )
    (corpus / "beta.md").write_text(
        "# Beta\n\nbeta beta beta\n",
        encoding="utf-8",
    )
    built = root / "index"
    RagCLI().index(
        max_chunk_size=2000,
        corpus_dir=str(corpus),
        index_dir=str(built),
        workers=1,
    )
    return built


@pytest.fixture(scope="module")
def loaded(index_dir: Path) -> LoadedIndex:
    """Load the tiny generation once for injected retrievers."""
    return IndexStore(index_dir).load()


@pytest.fixture()
def dataset(tmp_path: Path) -> Path:
    """Write an answered and an unanswered question with stable ids."""
    path = tmp_path / "dataset_docs_public.json"
    write_json(
        path,
        {
            "rag_questions": [
                {
                    "question_id": QUESTION_IDS[0],
                    "question": QUESTIONS[0],
                    "sources": [
                        {
                            "file_path": "corpus/alpha.py",
                            "first_character_index": 0,
                            "last_character_index": 10,
                        }
                    ],
                    "answer": "1",
                },
                {
                    "question_id": QUESTION_IDS[1],
                    "question": QUESTIONS[1],
                },
            ]
        },
    )
    return path


def read_results(output: Path) -> StudentSearchResults:
    """Parse a written result with the exact public contract."""
    return StudentSearchResults.model_validate_json(read_text(output))


def injected_pipeline(
    index_dir: Path,
    loaded: LoadedIndex,
    *,
    k: int = 5,
    progress: bool = False,
) -> SearchPipeline:
    """Build a pipeline backed by an already-loaded index."""
    pipeline = SearchPipeline(index_dir, k=k, progress=progress)
    pipeline.retriever = Retriever.from_loaded(loaded)
    return pipeline


def test_run_writes_valid_results_and_preserves_ids(
    index_dir: Path,
    loaded: LoadedIndex,
    dataset: Path,
    tmp_path: Path,
) -> None:
    """Ids and questions come from the dataset, never from a fresh uuid."""
    pipeline = injected_pipeline(
        index_dir,
        loaded,
        k=2,
        progress=False,
    )

    output = pipeline.run(dataset, tmp_path / "out")
    payload = read_results(output)

    assert output == tmp_path / "out" / "dataset_docs_public.json"
    assert output.is_file()
    assert payload.k == 2
    assert len(payload.search_results) == 2
    assert [item.question_id for item in payload.search_results] == list(
        QUESTION_IDS
    )
    assert [item.question for item in payload.search_results] == list(
        QUESTIONS
    )
    assert all(item.retrieved_sources for item in payload.search_results)


def test_sources_stay_valid_and_capped(
    index_dir: Path,
    loaded: LoadedIndex,
    dataset: Path,
    tmp_path: Path,
) -> None:
    """The pipeline forwards retriever sources without altering their spans."""
    payload = read_results(
        injected_pipeline(
            index_dir,
            loaded,
            k=1,
            progress=False,
        ).run(dataset, tmp_path / "out")
    )

    for item in payload.search_results:
        assert len(item.retrieved_sources) <= 1
        for source in item.retrieved_sources:
            assert source.file_path.startswith("corpus/")
            assert 0 <= source.first_character_index
            assert source.first_character_index < source.last_character_index
            assert (
                source.last_character_index - source.first_character_index
                <= 2000
            )


def test_output_directory_is_created(
    index_dir: Path,
    loaded: LoadedIndex,
    dataset: Path,
    tmp_path: Path,
) -> None:
    """A nested, non-existent save_directory is created automatically."""
    destination = tmp_path / "data" / "output" / "search_results" / "Docs"

    output = injected_pipeline(
        index_dir,
        loaded,
        k=1,
        progress=False,
    ).run(dataset, destination)

    assert output.is_file()
    assert output.parent == destination


def test_k_zero_writes_empty_results_without_index(
    dataset: Path,
    tmp_path: Path,
) -> None:
    """k=0 must not read a missing index and must still emit valid JSON."""
    pipeline = SearchPipeline(
        tmp_path / "missing-index",
        k=0,
        progress=False,
    )

    payload = read_results(pipeline.run(dataset, tmp_path / "out"))

    assert payload.k == 0
    assert len(payload.search_results) == 2
    assert all(
        item.retrieved_sources == [] for item in payload.search_results
    )


def test_empty_question_returns_no_sources_and_keeps_the_batch(
    index_dir: Path,
    loaded: LoadedIndex,
    tmp_path: Path,
) -> None:
    """One empty question does not prevent the next one from being searched."""
    dataset = tmp_path / "empty_question.json"
    write_json(
        dataset,
        {
            "rag_questions": [
                {"question_id": "empty", "question": "   "},
                {"question_id": "valid", "question": "alpha"},
            ]
        },
    )

    payload = read_results(
        injected_pipeline(
            index_dir,
            loaded,
            k=2,
            progress=False,
        ).run(dataset, tmp_path / "out")
    )

    by_id = {item.question_id: item for item in payload.search_results}
    assert by_id["empty"].retrieved_sources == []
    assert by_id["valid"].retrieved_sources


def test_negative_k_is_rejected(tmp_path: Path) -> None:
    """A negative k is a caller error, reported before any file is read."""
    with pytest.raises(ValueError, match="non-negative"):
        SearchPipeline(tmp_path, k=-1)


def test_missing_dataset_raises_file_not_found(
    index_dir: Path,
    tmp_path: Path,
) -> None:
    """A missing input file surfaces as a controlled FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        SearchPipeline(index_dir, k=1, progress=False).run(
            tmp_path / "absent.json",
            tmp_path / "out",
        )


def test_malformed_dataset_json_is_actionable(
    index_dir: Path,
    tmp_path: Path,
) -> None:
    """Invalid JSON names the offending file instead of leaking a traceback."""
    dataset = tmp_path / "broken.json"
    dataset.write_text("{not json", encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid dataset"):
        SearchPipeline(index_dir, k=1, progress=False).run(
            dataset,
            tmp_path / "out",
        )


def test_wrong_dataset_shape_is_rejected(
    index_dir: Path,
    tmp_path: Path,
) -> None:
    """A structurally wrong dataset is rejected by the pydantic contract."""
    dataset = tmp_path / "wrong_shape.json"
    write_json(dataset, {"rag_questions": "not-a-list"})

    with pytest.raises(ValueError):
        SearchPipeline(index_dir, k=1, progress=False).run(
            dataset,
            tmp_path / "out",
        )


def test_missing_index_fails_once(tmp_path: Path) -> None:
    """A missing index is a configuration error, not a per-row skip."""
    dataset = tmp_path / "questions.json"
    write_json(
        dataset,
        {
            "rag_questions": [
                {"question_id": f"q-{i}", "question": "alpha"}
                for i in range(3)
            ]
        },
    )

    with pytest.raises(FileNotFoundError):
        SearchPipeline(
            tmp_path / "missing-index",
            k=1,
            progress=False,
        ).run(dataset, tmp_path / "out")


def test_injected_retriever_never_touches_disk(
    tmp_path: Path,
    loaded: LoadedIndex,
    dataset: Path,
) -> None:
    """from_loaded makes a fake index_dir harmless for the whole batch."""
    payload = read_results(
        injected_pipeline(
            tmp_path / "does-not-exist",
            loaded,
            k=1,
            progress=False,
        ).run(dataset, tmp_path / "out")
    )

    assert all(item.retrieved_sources for item in payload.search_results)


def test_per_question_error_is_isolated(
    index_dir: Path,
    loaded: LoadedIndex,
    dataset: Path,
    tmp_path: Path,
    capfd: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failing question warns on stderr but keeps the rest of the batch."""
    pipeline = injected_pipeline(index_dir, loaded, k=1, progress=False)
    original = pipeline.retriever.search

    def failing_search(query: str, k: int = 5) -> list[MinimalSource]:
        if query == "beta":
            raise ValueError("boom")
        return original(query, k)

    monkeypatch.setattr(pipeline.retriever, "search", failing_search)

    payload = read_results(pipeline.run(dataset, tmp_path / "out"))
    captured = capfd.readouterr()
    by_id = {item.question_id: item for item in payload.search_results}

    assert by_id["id-answered"].retrieved_sources
    assert by_id["id-unanswered"].retrieved_sources == []
    assert "skipping question id-unanswered" in captured.err


def test_progress_toggle(
    index_dir: Path,
    loaded: LoadedIndex,
    dataset: Path,
    tmp_path: Path,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """The bar is opt-in and never writes to the CLI result stream."""
    injected_pipeline(index_dir, loaded, k=1, progress=False).run(
        dataset,
        tmp_path / "quiet",
    )
    quiet = capfd.readouterr()
    injected_pipeline(index_dir, loaded, k=1, progress=True).run(
        dataset,
        tmp_path / "loud",
    )
    loud = capfd.readouterr()

    assert "search_dataset" not in quiet.err
    assert "search_dataset" in loud.err


def test_cli_search_dataset_reports_the_saved_path(
    index_dir: Path,
    dataset: Path,
    tmp_path: Path,
) -> None:
    """Fire surface returns the exact message expected by the subject."""
    output = tmp_path / "out" / "dataset_docs_public.json"

    message = RagCLI().search_dataset(
        str(dataset),
        k=1,
        save_directory=str(output.parent),
        index_dir=str(index_dir),
        progress=False,
    )

    assert message == f"Saved student_search_results to {output.as_posix()}"
    assert output.is_file()


@pytest.mark.slow
@pytest.mark.integration
def test_public_docs_dataset_batch(tmp_path: Path) -> None:
    """The real 199-question dataset stays within the batch budget."""
    index = Path(DEFAULT_INDEX_DIR)
    dataset = Path(
        "data/datasets/UnansweredQuestions/dataset_docs_public.json"
    )
    if not (index / "manifest.json").is_file():
        pytest.skip("run make index first")
    expected = len(RagDataset.model_validate_json(read_text(dataset)).rag_questions)

    started = time.perf_counter()
    output = SearchPipeline(index, k=5, progress=False).run(
        dataset,
        tmp_path,
    )
    elapsed = time.perf_counter() - started

    payload = read_results(output)
    assert payload.k == 5
    assert len(payload.search_results) == expected
    assert all(
        len(item.retrieved_sources) <= 5 for item in payload.search_results
    )
    assert elapsed < 45.0
