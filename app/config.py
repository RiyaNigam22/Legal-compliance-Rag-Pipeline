from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # Corpus / ingestion
    DOCUMENT_ID: str = "dpdp_act_2023"
    RAW_CORPUS_PATH: str = "corpus/raw/dpdp_act_2023.txt"
    CHROMA_DIR: str = "corpus/processed/chroma_db"
    CHROMA_COLLECTION: str = "dpdp_chunks"
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
    USE_MOCK_EMBEDDER: bool = False  # set True only for offline/CI smoke tests

    # Retrieval
    RETRIEVE_TOP_K: int = 5
    RETRIEVE_CANDIDATE_K: int = 20
    USE_RERANKER: bool = True
    RERANKER_MODEL: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # Generation
    LLM_PROVIDER: str = "openrouter"
    OPENROUTER_API_KEY: str = ""
    OPENROUTER_MODEL: str = "nvidia/nemotron-3-ultra-550b-a55b:free"
    ANTHROPIC_MODEL: str = "claude-sonnet-4-6"
    GEMINI_MODEL: str = "gemini-flash-latest"
    CONFIDENCE_THRESHOLD: float = 0.015

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()