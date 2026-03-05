"""Centralized settings management for the RAG system.

This module provides a Pydantic-based `Settings` class that loads configuration
from a `.env` file and environment variables. It ensures that all configuration
is validated, type-checked, and available from a single, globally accessible
`settings` instance.

Configuration Priority (highest to lowest):
1. Environment variables (set in your shell or deployment environment)
2. .env file (for local development and secrets)
3. Field defaults in the Settings class below

Example .env file:
    # API Keys
    OPENAI_API_KEY=sk-...
    ANTHROPIC_API_KEY=sk-ant-...
    MISTRAL_API_TOKEN=...
    
    # Provider Selection
    LLM_PROVIDER=ollama
    EMBEDDINGS_PROVIDER=mistral
    
    # Models
    LLM_MODEL=llama3
    EMBEDDINGS_MODEL=mistral-embed
    
    # RAG Configuration
    TEMPERATURE=0.0
    CHUNK_SIZE=1000
    MAX_CONTEXTS=5
    
    # Feature Flags
    ENABLE_HYDE=true
    ENABLE_GRAPH_RAG=true
"""

import os
from typing import List, Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Manages application settings using Pydantic and environment variables.

    This class defines all configurable parameters for the application, from
    API keys and model names to feature flags and directory paths. Pydantic
    automatically reads values from a `.env` file and environment variables,
    validates them, and assigns them to the class attributes.

    Attributes are defined using `pydantic.Field` to provide default values
    and descriptions, which also aids in generating documentation.
    """
    
    model_config = SettingsConfigDict(
        env_file='.env',
        env_file_encoding='utf-8',
        case_sensitive=False,
        extra='ignore'
    )
    
    # Application
    app_name: str = Field(default="RAG System", description="The name of the application.")
    app_version: str = Field(default="1.0.0", description="The version of the application.")
    debug: bool = Field(default=False, description="Enable or disable debug mode.")
    environment: str = Field(default="development", description="The deployment environment (e.g., 'development', 'production').")
    service_name: str = Field(default="rag-system", description="Logical service name used for logging and tracing.")
    
    # Directories
    base_dir: str = Field(default_factory=lambda: os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')), description="The base directory of the project (rag_pipline root).")
    storage_dir: str = Field(default="storage", description="The directory for persistent storage.")
    logs_dir: str = Field(default="logs", description="The directory for log files.")
    temp_dir: str = Field(default="temp", description="The directory for temporary files.")
    faiss_index_dir: str = Field(default="storage/faiss_index", description="The directory for storing the FAISS index.")
    knowledge_graph_dir: str = Field(default="storage/graph", description="The directory for storing the knowledge graph files.")
    
    # API Configuration
    ollama_base_url: str = Field(default="http://localhost:11434", description="The base URL for the Ollama API.")
    mistral_api_token: Optional[str] = Field(default=None, description="The API token for Mistral AI.")
    openai_api_key: Optional[str] = Field(default=None, description="The API key for OpenAI.")
    anthropic_api_key: Optional[str] = Field(default=None, description="The API key for Anthropic.")
    openrouter_api_key: Optional[str] = Field(default=None, description="The API key for OpenRouter.")
    hf_token: Optional[str] = Field(default=None, description="The token for Hugging Face Hub.")
    
    # Provider settings
    llm_provider: str = Field(default="ollama", description="The default LLM provider.")
    embeddings_provider: str = Field(default="mistral", description="The default embeddings provider.")
    
    # OpenRouter settings
    openrouter_base_url: str = Field(default="https://openrouter.ai/api/v1", description="The base URL for the OpenRouter API.")
    
    # Models
    embeddings_model: str = Field(default="mistral-embed", description="The model name for generating embeddings.")
    cross_encoder_model: str = Field(default="DiTy/cross-encoder-russian-msmarco", description="The model name for the cross-encoder reranker.")
    llm_model: str = Field(default="llama3", description="The default LLM for generation.")
    eval_model: str = Field(default="llama3", description="The model used for evaluation tasks.")
    eval_provider: Optional[str] = Field(default=None, description="Optional provider override used when running evaluations.")
    hyde_model: str = Field(default="llama3", description="The model used for the HyDE strategy.")
    refine_model: str = Field(default="llama3", description="The model used for the Refine strategy.")
    fusion_model: str = Field(default="llama3", description="The model used for RAG Fusion.")
    
    # ReAct Agent Configuration
    react_max_iterations: int = Field(
        default=5, ge=1, le=20,
        description="Maximum number of thought-action-observation cycles for ReAct agent."
    )
    react_min_answer_length: int = Field(
        default=20, ge=10, le=500,
        description="Minimum length for final answer from ReAct agent (in characters)."
    )
    react_max_preview_docs: int = Field(
        default=3, ge=1, le=10,
        description="Maximum number of documents to show in agent's thought preview."
    )
    
    # RAG Configuration
    # Chunking - RAG Challenge 2 optimized settings
    chunk_size: int = Field(default=300, ge=100, le=5000, description="Chunk size in tokens (300 = RAG Challenge 2 winner optimal)")
    chunk_overlap: int = Field(default=50, ge=0, le=1000, description="Overlap between chunks in tokens (50 = 16.7% overlap, optimal)")
    use_token_splitter: bool = Field(default=True, description="Use tiktoken-based token counting (recommended)")
    tiktoken_model: str = Field(default="gpt-4o", description="Model for tiktoken encoder")
    markdown_separators: List[str] = Field(
        default_factory=lambda: [
            "\n\n",
            "\n",
            " ",
            ".",
            ",",
            "",
        ],
        description="A list of separators for splitting Markdown text."
    )
    max_contexts: int = Field(default=3, ge=1, le=10, description="The maximum number of context documents to retrieve.")
    rerank_candidates: int = Field(default=50, ge=1, le=500, description="Max number of documents to pass to reranker.")
    bm25_k: int = Field(default=3, ge=1, le=50, description="The number of top results for the BM25 retriever.")
    vector_k: int = Field(default=3, ge=1, le=50, description="The number of top results for the vector retriever.")
    
    # Ensemble weights: [BM25, Vector]
    # For Russian language: 0.4/0.6 provides better balance
    # RAG Challenge 2 didn't use BM25, but for Russian + single-domain it helps
    ensemble_weights: List[float] = Field(
        default=[0.4, 0.6],
        description="Ensemble weights [BM25, Vector]. Optimized for Russian language"
    )
    
    # BM25 optimization
    bm25_use_lemmatization: bool = Field(
        default=False,
        description="Use lemmatization for BM25 (slower but more accurate for Russian)"
    )

    # Strategy tunables
    strategy_timeout: int = Field(
        default=30,
        ge=1,
        le=300,
        description="Default timeout (seconds) applied to strategy LLM calls (HyDE, RAG-Fusion, Refine)."
    )
    fusion_max_variants: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Maximum number of query variants generated by RAG-Fusion."
    )
    refine_max_context_docs: int = Field(
        default=10,
        ge=1,
        le=50,
        description="Maximum number of documents passed into answer refinement."
    )
    refine_max_context_chars: int = Field(
        default=50000,
        ge=1000,
        description="Maximum number of characters retained in refinement context."
    )

    # Graph / NLP extraction settings
    enable_hf_ner: bool = Field(default=False, description="Enable Hugging Face transformers NER backend.")
    enable_spacy_ner: bool = Field(default=True, description="Enable spaCy NER backend (fallback if HF disabled/unavailable).")
    relation_patterns_path: str = Field(
        default="src/modules/graph/config/relations.yaml",
        description="Path (relative to base_dir or absolute) to relations YAML config."
    )
    enable_relationship_improvements: bool = Field(
        default=True,
        description="Enable typed, evidence-backed relationship enhancements in the graph."
    )
    enable_llm_relation_extraction: bool = Field(
        default=False,
        description="Enable LLM-based relation extraction in addition to rules."
    )
    graph_entity_window_size: int = Field(
        default=5, ge=1, le=50,
        description="Sliding window size for entity co-occurrence when building graph."
    )
    graph_cooccurrence_mode: str = Field(
        default="sentence",
        description="Co-occurrence counting mode: 'window' or 'sentence'."
    )
    canonicalizer_use_unidecode: bool = Field(
        default=False,
        description="Transliterate to ASCII in canonicalizer normalization (usually off for Russian)."
    )
    graph_centrality_approximate: bool = Field(
        default=True,
        description="Use approximate betweenness centrality for large graphs."
    )
    graph_centrality_sample_k: int = Field(
        default=128, ge=1,
        description="Sample size k for approximate betweenness centrality."
    )
    graph_centrality_approx_threshold: int = Field(
        default=400, ge=1,
        description="Node count threshold to switch to approximate centrality."
    )

    # Evaluation configuration
    evaluation_metrics: List[str] = Field(
        default_factory=lambda: ["context_recall", "faithfulness", "answer_correctness"],
        description=(
            "List of evaluation metrics to run (order matters). Supported names: "
            "'context_recall', 'context_precision', 'faithfulness', 'factual_correctness', "
            "'answer_correctness', 'answer_relevancy'."
        ),
    )
    evaluation_skip_missing_metrics: bool = Field(
        default=True,
        description=(
            "Skip metrics that are unavailable in the installed ragas version. "
            "If False, missing metrics will raise an error."
        ),
    )
    
    # LLM Configuration
    temperature: float = Field(default=0.0, ge=0.0, le=2.0, description="The temperature for LLM generation (0.0 = deterministic).")
    max_tokens: int = Field(default=4096, ge=256, description="The maximum number of tokens for LLM generation.")

    # Timeouts & Retries
    llm_timeout: int = Field(
        default=60,
        ge=1,
        description="LLM request timeout in seconds",
    )
    embedding_timeout: int = Field(
        default=30,
        ge=1,
        description="Embedding request timeout in seconds",
    )
    max_retries: int = Field(
        default=3,
        ge=0,
        description="Maximum retry attempts for transient errors",
    )
    retry_delay: float = Field(
        default=1.0,
        ge=0.0,
        description="Initial retry delay (seconds) for exponential backoff",
    )

    # Rate limiting (application-level)
    rate_limit_requests: int = Field(
        default=100,
        ge=1,
        description="Allowed requests per minute per user",
    )
    rate_limit_tokens: int = Field(
        default=100000,
        ge=1,
        description="Allowed tokens per minute per user (estimate)",
    )

    # Circuit breaker
    circuit_breaker_threshold: int = Field(
        default=5,
        ge=1,
        description="Consecutive failures before opening circuit",
    )
    circuit_breaker_timeout: int = Field(
        default=60,
        ge=1,
        description="Seconds to keep circuit open before half-open",
    )

    # Caching (optional Redis)
    enable_redis_cache: bool = Field(
        default=False, description="Enable Redis-backed cache for LLM responses"
    )
    redis_host: str = Field(default="localhost", description="Redis host")
    redis_port: int = Field(default=6379, ge=1, le=65535, description="Redis port")
    redis_db: int = Field(default=0, ge=0, description="Redis DB index")
    redis_password: Optional[str] = Field(default=None, description="Redis password (optional)")
    llm_cache_ttl: int = Field(default=3600, ge=1, description="LLM cache TTL seconds")
    
    # Advanced RAG Features (from RAG Challenge Winner)
    enable_parent_document_retrieval: bool = Field(default=True, description="Enable Parent Document Retrieval - return full pages instead of chunks.")
    parent_deduplicate: bool = Field(default=True, description="Deduplicate parent pages when parent document retrieval is enabled.")
    enable_llm_reranking: bool = Field(default=False, description="Enable LLM-based reranking after cross-encoder (expensive but effective).")
    enable_query_routing: bool = Field(default=True, description="Enable query type classification and routing.")
    enable_structured_output: bool = Field(default=True, description="Use structured output with Self-Consistency Chain-of-Thought prompts.")
    
    # LLM Reranking Settings
    llm_reranking_sample_size: int = Field(default=30, ge=5, le=100, description="Number of documents to rerank with LLM.")
    llm_reranking_weight: float = Field(default=0.7, ge=0.0, le=1.0, description="Weight for LLM score (vs vector score).")
    llm_reranking_parallel: int = Field(default=4, ge=1, le=32, description="Number of parallel LLM reranking requests.")
    
    # Query Routing Settings
    routing_use_llm: bool = Field(default=False, description="Use LLM for query classification (more accurate but slower).")
    
    # Parallel Processing
    parallel_requests: int = Field(default=10, ge=1, le=50, description="Maximum parallel API requests.")
    
    # Device Configuration
    device: str = Field(default="cpu", description="The computation device ('cpu', 'cuda', 'mps', or 'auto').")

    # Text loading
    text_encoding: str = Field(default="utf-8", description="The default encoding for loading text files.")
    text_errors: str = Field(default="ignore", description="The error handling strategy for text decoding.")
    max_upload_mb: int = Field(default=50, ge=1, le=1024, description="Maximum upload size per file in megabytes.")

    # Indexing / Serialization
    faiss_allow_dangerous_deserialization: bool = Field(
        default=True, 
        description="Allow FAISS deserialization from local storage. Safe for local use with trusted data. Set to False in production if loading untrusted indices."
    )
    
    # Logging
    log_level: str = Field(default="INFO", description="The logging level.")
    log_format: str = Field(default="%(asctime)s - %(name)s - %(levelname)s - %(message)s", description="The format string for log messages.")
    log_to_files: bool = Field(default=True, description="Whether to write logs to files.")
    sentry_dsn: Optional[str] = Field(default=None, description="The DSN for Sentry integration.")
    
    # Feature Flags
    enable_hyde: bool = Field(default=True, description="Enable or disable the HyDE strategy.")
    enable_rag_fusion: bool = Field(default=True, description="Enable or disable RAG Fusion.")
    enable_reranking: bool = Field(default=True, description="Enable or disable reranking.")
    enable_graph_rag: bool = Field(default=True, description="Enable or disable GraphRAG.")
    enable_refine: bool = Field(default=True, description="Enable or disable the Refine strategy.")

    # Answering Enhancements
    enable_question_routing: bool = Field(
        default=True,
        description="Enable rule-based question routing (boolean/numeric/list/procedural/name/comparative). Recommended for better accuracy.",
    )
    
    # Monitoring / Metrics
    enable_prometheus: bool = Field(default=False, description="Enable Prometheus metrics exporter.")
    prometheus_port: int = Field(default=8000, ge=1024, le=65535, description="Prometheus metrics HTTP port.")

    @property
    def enable_structured_prompts(self) -> bool:
        """Backward-compatible alias for structured output flag."""
        return self.enable_structured_output

    @enable_structured_prompts.setter
    def enable_structured_prompts(self, value: bool) -> None:
        self.enable_structured_output = bool(value)

    @field_validator('ensemble_weights')
    @classmethod
    def validate_ensemble_weights(cls, v: List[float]) -> List[float]:
        """Validates that ensemble weights sum to 1.0."""
        if len(v) != 2:
            raise ValueError("Ensemble weights must contain exactly 2 values.")
        if not abs(sum(v) - 1.0) < 0.01:
            raise ValueError("Ensemble weights must sum to 1.0.")
        return v
    
    @field_validator('environment')
    @classmethod
    def normalize_environment(cls, value: str) -> str:
        """Normalizes environment names and falls back to 'development'."""
        cleaned = (value or "").strip().lower()
        return cleaned or "development"
    
    @field_validator('service_name')
    @classmethod
    def validate_service_name(cls, value: str) -> str:
        """Ensures service name is non-empty and trimmed."""
        cleaned = (value or "").strip()
        if not cleaned:
            raise ValueError("service_name cannot be empty.")
        return cleaned
    
    @field_validator('llm_provider')
    @classmethod
    def validate_llm_provider(cls, v: str) -> str:
        """Validates that the LLM provider is one of the supported options."""
        valid_providers = ["ollama", "openai", "anthropic", "openrouter", "mistral", "huggingface"]
        if v.lower() not in valid_providers:
            raise ValueError(f"Invalid LLM provider: {v}. Must be one of {valid_providers}")
        return v.lower()
    
    @field_validator('embeddings_provider')
    @classmethod
    def validate_embeddings_provider(cls, v: str) -> str:
        """Validates that the embeddings provider is one of the supported options."""
        valid_providers = ["mistral", "openai", "huggingface", "ollama", "frida", "qwen"]
        if v.lower() not in valid_providers:
            raise ValueError(f"Invalid embeddings provider: {v}. Must be one of {valid_providers}")
        return v.lower()

    @field_validator('eval_provider')
    @classmethod
    def validate_eval_provider(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        return cls.validate_llm_provider(v)

    @field_validator('graph_cooccurrence_mode')
    @classmethod
    def validate_cooccurrence_mode(cls, v: str) -> str:
        modes = {"window", "sentence"}
        val = v.lower().strip()
        if val not in modes:
            raise ValueError(f"Invalid graph_cooccurrence_mode: {v}. Must be one of {sorted(modes)}")
        return val

    @field_validator('evaluation_metrics')
    @classmethod
    def validate_evaluation_metrics(cls, v: List[str]) -> List[str]:
        allowed = {
            "context_recall",
            "context_precision",
            "faithfulness",
            "factual_correctness",
            "answer_correctness",
            "answer_relevancy",
        }
        out = []
        for name in v:
            if not isinstance(name, str):
                raise ValueError("evaluation_metrics must be a list of strings")
            lname = name.strip().lower()
            if lname not in allowed:
                raise ValueError(f"Unsupported evaluation metric: {name}. Allowed: {sorted(allowed)}")
            out.append(lname)
        # Ensure unique while preserving order
        seen = set()
        uniq = []
        for name in out:
            if name not in seen:
                seen.add(name)
                uniq.append(name)
        return uniq
    
    @field_validator('device')
    @classmethod
    def validate_device(cls, v: str) -> str:
        """Validates the device and resolves 'auto' to the best available option."""
        if v == "auto":
            import torch
            if torch.backends.mps.is_available():
                return "mps"
            elif torch.cuda.is_available():
                return "cuda"
            else:
                return "cpu"
        
        if v not in ["cpu", "cuda", "mps"]:
            raise ValueError(f"Invalid device: {v}. Must be 'cpu', 'cuda', 'mps', or 'auto'.")
        
        return v
    
    def get_absolute_path(self, relative_path: str) -> str:
        """Constructs an absolute path from a path relative to the base directory.

        Args:
            relative_path (str): The relative path.

        Returns:
            str: The absolute path.
        """
        if os.path.isabs(relative_path):
            return relative_path
        return os.path.join(self.base_dir, relative_path)
    
    @property
    def ollama_api_url(self) -> str:
        """Constructs the full Ollama API URL for generation."""
        return f"{self.ollama_base_url}/api/generate"
    
    def ensure_directories(self) -> None:
        """Ensures that all necessary directories defined in the settings exist."""
        directories = [
            self.get_absolute_path(self.storage_dir),
            self.get_absolute_path(self.logs_dir),
            self.get_absolute_path(self.temp_dir),
            self.get_absolute_path(self.faiss_index_dir),
            self.get_absolute_path(self.knowledge_graph_dir),
        ]
        
        for directory in directories:
            os.makedirs(directory, exist_ok=True)
    
    def to_dict(self) -> dict:
        """Converts the settings object to a dictionary.

        Returns:
            dict: A dictionary representation of the settings.
        """
        return self.model_dump()


# Global settings instance, accessible throughout the application.
settings = Settings()

# Ensure required directories exist when the settings module is imported.
settings.ensure_directories()
