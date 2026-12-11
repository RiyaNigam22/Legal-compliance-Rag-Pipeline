"""Thin pytest wrapper around test_ingestion_retrieval_pipeline.py's run(),
so CI can discover and run it as a normal test (that script is also runnable
standalone with `python tests/test_ingestion_retrieval_pipeline.py`)."""

from tests.test_ingestion_retrieval_pipeline import run


def test_ingestion_retrieval_pipeline_smoke():
    run()  # raises/asserts internally on failure
