"""Nemotron embeddings wrapper for LangChain integration.

nvidia/llama-embed-nemotron-8b is a state-of-the-art embedding model that achieves
top performance on MTEB benchmarks with 8B parameters.

Key features:
- #1 on MMTEB multilingual leaderboard (as of Oct 2025)
- Borda rank 39,573, Average score 69.46
- Efficient 8B parameter model based on Llama-3.1-8B
- Supports long context (up to 32,768 tokens)
- Optimized for multilingual retrieval, reranking, classification
- Instruction-aware architecture for improved performance

Reference: https://huggingface.co/nvidia/llama-embed-nemotron-8b
Documentation: Requires trust_remote_code=True and specific instruction format
"""

from typing import List, Optional
import os
import importlib.util
from langchain.embeddings.base import Embeddings

# Try to import SentenceTransformer directly for better control
try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False

_huggingface_embeddings_cls = None
_huggingface_source = None

try:
    from langchain_huggingface import HuggingFaceEmbeddings as _HFEmb

    _huggingface_embeddings_cls = _HFEmb
    _huggingface_source = "langchain_huggingface"
except ImportError:
    try:
        from langchain_community.embeddings import HuggingFaceEmbeddings as _CommunityHFEmb

        _huggingface_embeddings_cls = _CommunityHFEmb
        _huggingface_source = "langchain_community"
    except ImportError:
        _huggingface_embeddings_cls = None
        _huggingface_source = None

from src.core.logging import get_logger

logger = get_logger(__name__)

# Default task instruction for retrieval (from official docs)
DEFAULT_TASK_INSTRUCTION = "Given a question, retrieve passages that answer the question"
FLASH_ATTENTION_DOC_URL = "https://huggingface.co/docs/transformers/perf_infer_gpu_one#flashattention-2"


def _flash_attn_package_available() -> bool:
    """Detect whether FlashAttention 2 (flash_attn) is importable."""
    try:
        from transformers.utils import is_flash_attn_greater_or_equal_2  # type: ignore

        try:
            return bool(is_flash_attn_greater_or_equal_2())
        except Exception:
            # Fall back to manual import check if helper fails
            pass
    except Exception:
        pass

    try:
        return importlib.util.find_spec("flash_attn") is not None
    except Exception:
        return False


_FLASH_ATTN_AVAILABLE = _flash_attn_package_available()


def _resolve_attention_impl(device: Optional[str]) -> tuple[str, Optional[str]]:
    """Return best attention implementation and reason if flash attention is unavailable."""
    device_str = str(device or "")
    if "cuda" not in device_str:
        return "eager", "non-CUDA device"
    if not _FLASH_ATTN_AVAILABLE:
        return "eager", "flash_attn package not installed"
    try:
        import torch

        if not torch.cuda.is_available():
            return "eager", "CUDA device not visible to torch"
    except ImportError:
        return "eager", "torch not installed"
    except Exception as exc:  # pragma: no cover - defensive
        return "eager", f"torch cuda check failed: {exc}"

    return "flash_attention_2", None


class NemotronEmbeddings(Embeddings):
    """LangChain-compatible Nemotron embeddings.
    
    nvidia/llama-embed-nemotron-8b is a SOTA multilingual embedding model (#1 MMTEB).
    
    Model is instruction-aware and requires special formatting:
    - Queries: "Instruct: {task}\nQuery: {query}"
    - Documents: No instruction needed
    
    Official docs: https://huggingface.co/nvidia/llama-embed-nemotron-8b
    
    Example:
        ```python
        # Basic usage with default retrieval task
        embeddings = NemotronEmbeddings(device="cuda")
        
        # Custom task instruction 
        embeddings = NemotronEmbeddings(
            device="cuda",
            task_instruction="Retrieve similar documents for the query"
        )
        
        # Embed documents (no instruction)
        doc_embeddings = embeddings.embed_documents(["Text 1", "Text 2"])
        
        # Embed query (with instruction)
        query_embedding = embeddings.embed_query("Search query")
        ```
    """
    
    def __init__(
        self,
        model_name: str = "nvidia/llama-embed-nemotron-8b",
        device: str = "cpu",
        task_instruction: Optional[str] = None,
        encode_kwargs: Optional[dict] = None,
        normalize_embeddings: bool = True,
        **kwargs
    ):
        """Initialize Nemotron embeddings.
        
        Args:
            model_name: Model name from HuggingFace
            device: Device to run on ('cpu', 'cuda', 'mps')
            task_instruction: Custom task instruction for queries (default: retrieval task)
            encode_kwargs: Additional kwargs for encoding
            normalize_embeddings: Whether to L2-normalize embeddings
            **kwargs: Additional arguments passed to HuggingFaceEmbeddings
        """
        self.model_name = model_name
        self.device = device
        self.task_instruction = task_instruction or DEFAULT_TASK_INSTRUCTION
        
        # Default encode kwargs (smaller batch for 8B model)
        default_encode_kwargs = {
            'normalize_embeddings': normalize_embeddings,
            'batch_size': 2,  # Smaller batch for 8B model
        }
        
        if encode_kwargs:
            default_encode_kwargs.update(encode_kwargs)
        
        logger.info(f"Initializing Nemotron embeddings: {model_name}")
        logger.info(f"  Device: {device}")
        logger.info(f"  Task instruction: '{self.task_instruction}'")
        logger.info(f"  Normalize: {normalize_embeddings}")
        logger.info("  Requires trust_remote_code=True")
        
        if _huggingface_embeddings_cls is None and not SENTENCE_TRANSFORMERS_AVAILABLE:
            raise ImportError(
                "Neither HuggingFace embeddings nor sentence-transformers is available. "
                "Install ``sentence-transformers`` or ``langchain-huggingface``."
            )

        try:
            # Для Nemotron ОБЯЗАТЕЛЬНО используем прямой SentenceTransformer
            # потому что HuggingFaceEmbeddings может не передавать trust_remote_code правильно
            if SENTENCE_TRANSFORMERS_AVAILABLE:
                logger.info("  Using direct SentenceTransformer integration")
                
                # Prepare model_kwargs according to official Nemotron docs
                model_kwargs = {}
                
                # Attention implementation
                device_str = str(device or "")
                is_cuda = "cuda" in device_str
                attn_impl, flash_reason = _resolve_attention_impl(device_str)
                model_kwargs["attn_implementation"] = attn_impl

                if flash_reason and is_cuda:
                    logger.info(
                        "  FlashAttention2 unavailable (%s); falling back to 'eager'. See %s",
                        flash_reason,
                        FLASH_ATTENTION_DOC_URL,
                    )
                elif attn_impl == "flash_attention_2":
                    logger.info("  Using flash_attention_2 attention")
                
                # Dtype optimization
                try:
                    import torch
                    if is_cuda or device == "mps":
                        model_kwargs["torch_dtype"] = torch.bfloat16
                        logger.info(f"  Using bfloat16 precision on {device}")
                    else:
                        model_kwargs["torch_dtype"] = torch.float32
                except ImportError:
                    pass
                
                # Device map for automatic offloading
                if is_cuda:
                    model_kwargs["device_map"] = device
                    logger.info(f"  Using device_map={device}")
                
                # Tokenizer kwargs
                tokenizer_kwargs = {"padding_side": "left"}
                
                logger.info(f"  Model kwargs: {model_kwargs}")
                logger.info(f"  Tokenizer kwargs: {tokenizer_kwargs}")
                logger.info("  Setting trust_remote_code=True (REQUIRED for Nemotron)")
                
                # Create SentenceTransformer directly with trust_remote_code=True
                self.model = SentenceTransformer(
                    model_name,
                    trust_remote_code=True,  # CRITICAL!
                    model_kwargs=model_kwargs,
                    tokenizer_kwargs=tokenizer_kwargs,
                )
                
                # Store for embeddings methods
                self._normalize = normalize_embeddings
                self._batch_size = default_encode_kwargs.get('batch_size', 2)
                
                logger.info("✅ Nemotron loaded successfully via SentenceTransformer")
                return  # Exit early - we're using direct ST, not HF wrapper
            
            # Fallback to HuggingFaceEmbeddings (может не работать с trust_remote_code)
            # --- Prepare kwargs & enforce Nemotron requirements ---
            model_kwargs = dict(kwargs.get("model_kwargs", {}))
            model_kwargs["device"] = device

            # 1) Enforce trust_remote_code=True both top-level and model_kwargs
            incoming_trust = kwargs.get("trust_remote_code")
            if incoming_trust is False or model_kwargs.get("trust_remote_code") is False:
                logger.warning("Nemotron requires trust_remote_code=True; overriding False to True.")

            supports_extra_kwargs = (_huggingface_source == "langchain_huggingface")
            if supports_extra_kwargs:
                kwargs["trust_remote_code"] = True
            else:
                kwargs.pop("trust_remote_code", None)
            model_kwargs["trust_remote_code"] = True

            # 2) Tokenizer kwargs (per NVIDIA docs)
            tok_kwargs = dict(kwargs.get("tokenizer_kwargs", {}))
            tok_kwargs.setdefault("padding_side", "left")
            if supports_extra_kwargs:
                kwargs["tokenizer_kwargs"] = tok_kwargs
            else:
                kwargs.pop("tokenizer_kwargs", None)

            # 3) Attention impl & dtype defaults
            #    flash_attention_2 — на CUDA; на CPU/MPS откатываемся в 'eager'
            effective_device = model_kwargs.get("device", device)
            is_cuda = "cuda" in str(effective_device)
            if "attn_implementation" not in model_kwargs:
                attn_impl, flash_reason = _resolve_attention_impl(effective_device)
                model_kwargs["attn_implementation"] = attn_impl
                if flash_reason and is_cuda:
                    logger.info(
                        "  FlashAttention2 unavailable (%s); falling back to 'eager'. See %s",
                        flash_reason,
                        FLASH_ATTENTION_DOC_URL,
                    )
                elif attn_impl == "flash_attention_2":
                    logger.info("  Using flash_attention_2 attention")

            # dtype policy: try BF16 on CUDA/MPS → else FP16 на CUDA → else FP32
            if "torch_dtype" not in model_kwargs:
                try:
                    import torch

                    if is_cuda:
                        # многие RTX/A100 спокойно работают в BF16
                        model_kwargs["torch_dtype"] = torch.bfloat16
                    elif device == "mps":
                        model_kwargs["torch_dtype"] = torch.bfloat16
                    else:
                        model_kwargs["torch_dtype"] = torch.float32
                except Exception:
                    # если torch не доступен — ничего не ставим, дадим фреймворку решить
                    pass

            # 4) Environment fallback for some SentenceTransformer paths
            if os.environ.get("TRUST_REMOTE_CODE") not in ("1", "true", "True"):
                os.environ["TRUST_REMOTE_CODE"] = "1"
                logger.info("  Set TRUST_REMOTE_CODE=1 (env fallback)")

            # 5) Put back model_kwargs into kwargs for HF embeddings wrapper
            kwargs["model_kwargs"] = model_kwargs

            logger.info("  Loading Nemotron with:")
            logger.info(f"    top-level trust_remote_code={kwargs.get('trust_remote_code')}")
            logger.info(
                f"    model_kwargs: device={model_kwargs.get('device')}, "
                f"attn={model_kwargs.get('attn_implementation')}, "
                f"dtype={model_kwargs.get('torch_dtype')}, "
                f"trust_remote_code={model_kwargs.get('trust_remote_code')}"
            )
            if supports_extra_kwargs:
                logger.info(f"    tokenizer_kwargs: padding_side={tok_kwargs.get('padding_side')}")

            self.embeddings = _huggingface_embeddings_cls(
                model_name=model_name,
                encode_kwargs=default_encode_kwargs,
                **kwargs
            )

            logger.info("Nemotron embeddings loaded successfully")
            logger.info("  HuggingFace backend: %s", _huggingface_source or "unknown")
        except Exception as e:
            logger.error(f"Failed to load Nemotron model: {e}")
            logger.error("Make sure you have:")
            logger.error("  1. transformers >= 4.51.0")
            logger.error("  2. sentence-transformers installed")
            logger.error("  3. Accepted model terms at https://hf.co/nvidia/llama-embed-nemotron-8b")
            raise
    
    def _format_query(self, query: str) -> str:
        """Format query with instruction according to official docs.
        
        Format: "Instruct: {task_instruction}\\nQuery: {query}"
        
        Args:
            query: Raw query text
            
        Returns:
            Formatted query with instruction
        """
        return f"Instruct: {self.task_instruction}\nQuery: {query}"
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed documents for indexing.
        
        According to official docs, documents should NOT have any instruction.
        
        Args:
            texts: List of document texts
            
        Returns:
            List of embedding vectors
        """
        logger.debug(f"Embedding {len(texts)} documents (no instruction)")
        
        # Check if using direct SentenceTransformer
        if hasattr(self, 'model') and isinstance(self.model, SentenceTransformer):
            embeddings = self.model.encode(
                texts,
                batch_size=self._batch_size,
                normalize_embeddings=self._normalize,
                convert_to_numpy=True
            )
            return embeddings.tolist()
        else:
            # Fallback to HuggingFaceEmbeddings wrapper
            return self.embeddings.embed_documents(texts)
    
    def embed_query(self, text: str) -> List[float]:
        """Embed a query for retrieval.
        
        Queries are formatted with task instruction according to official docs.
        Format: "Instruct: {task_instruction}\\nQuery: {query}"
        
        Args:
            text: Query text
            
        Returns:
            Embedding vector
        """
        formatted_query = self._format_query(text)
        logger.debug(f"Embedding query with instruction: '{self.task_instruction[:50]}...'")
        
        # Check if using direct SentenceTransformer
        if hasattr(self, 'model') and isinstance(self.model, SentenceTransformer):
            embedding = self.model.encode(
                formatted_query,
                normalize_embeddings=self._normalize,
                convert_to_numpy=True
            )
            return embedding.tolist()
        else:
            # Fallback to HuggingFaceEmbeddings wrapper
            return self.embeddings.embed_query(formatted_query)
