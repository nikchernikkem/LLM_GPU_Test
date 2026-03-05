"""Qwen3 embeddings wrapper for LangChain integration.

Qwen3-Embedding is a state-of-the-art multilingual embedding model series (0.6B, 4B, 8B)
that ranks No.1 in MTEB multilingual leaderboard. It supports 100+ languages with
exceptional performance on retrieval, classification, and clustering tasks.

Key features:
- No.1 in MTEB multilingual (score 70.58 for 8B model)
- 32k context length (vs 512 for many other models)
- Flexible embedding dimensions (32 to 4096)
- Instruction-aware for task-specific optimization
- Multilingual Representation Learning (MRL) support

Reference: https://huggingface.co/Qwen/Qwen3-Embedding-8B
Paper: https://arxiv.org/abs/2506.05176
"""

from typing import List, Optional
from langchain.embeddings.base import Embeddings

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


class Qwen3Embeddings(Embeddings):
    """LangChain-compatible Qwen3 embeddings using sentence-transformers.
    
    Qwen3-Embedding models are optimized for multilingual retrieval and support
    instruction-aware encoding for better task performance. The models come in
    three sizes:
    - Qwen/Qwen3-Embedding-0.6B: Fast, lightweight (1024 dims)
    - Qwen/Qwen3-Embedding-4B: Balanced quality/speed (2560 dims)
    - Qwen/Qwen3-Embedding-8B: Best quality, SOTA multilingual (4096 dims)
    
    Example:
        ```python
        # Basic usage
        embeddings = Qwen3Embeddings(model_name="Qwen/Qwen3-Embedding-4B")
        
        # Embed documents
        doc_embeddings = embeddings.embed_documents(["Text 1", "Text 2"])
        
        # Embed query
        query_embedding = embeddings.embed_query("Search query")
        
        # With custom instruction (optional, can improve performance by 1-5%)
        embeddings_with_inst = Qwen3Embeddings(
            model_name="Qwen/Qwen3-Embedding-8B",
            query_instruction="Represent this query for retrieving relevant documents: "
        )
        ```
    
    Note:
        - Qwen3 models recommend using instructions in English for best results
        - Using instructions typically improves performance by 1-5%
        - Models support custom output dimensions via MRL (set in model config)
    """
    
    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-Embedding-4B",
        device: str = "cpu",
        encode_kwargs: Optional[dict] = None,
        query_instruction: Optional[str] = None,
        document_instruction: Optional[str] = None,
        normalize_embeddings: bool = True,
        **kwargs
    ):
        """Initialize Qwen3 embeddings.
        
        Args:
            model_name: Model name from HuggingFace. Options:
                - "Qwen/Qwen3-Embedding-0.6B" (fast, 1024 dims)
                - "Qwen/Qwen3-Embedding-4B" (recommended, 2560 dims)
                - "Qwen/Qwen3-Embedding-8B" (best quality, 4096 dims)
            device: Device to run on ('cpu', 'cuda', 'mps')
            encode_kwargs: Additional kwargs for encoding (batch_size, etc.)
            query_instruction: Optional instruction prefix for queries.
                Example: "Represent this query for retrieving relevant documents: "
            document_instruction: Optional instruction prefix for documents.
                Example: "Represent this document for retrieval: "
            normalize_embeddings: Whether to L2-normalize embeddings (recommended)
            **kwargs: Additional arguments passed to HuggingFaceEmbeddings
        """
        self.model_name = model_name
        self.device = device
        self.query_instruction = query_instruction
        self.document_instruction = document_instruction
        
        # Default encode kwargs optimized for Qwen3
        default_encode_kwargs = {
            'normalize_embeddings': normalize_embeddings,
            'batch_size': 16,  # Reduced from 32 for memory efficiency
        }
        
        if encode_kwargs:
            default_encode_kwargs.update(encode_kwargs)
        
        logger.info(f"Initializing Qwen3 embeddings: {model_name}")
        logger.info(f"  Device: {device}")
        logger.info(f"  Normalize: {normalize_embeddings}")
        if query_instruction:
            logger.info(f"  Query instruction: '{query_instruction[:50]}...'")
        if document_instruction:
            logger.info(f"  Document instruction: '{document_instruction[:50]}...'")
        
        if _huggingface_embeddings_cls is None:
            raise ImportError(
                "HuggingFace embeddings backend not available. Install ``langchain-huggingface`` "
                "or use a LangChain version that still provides HuggingFaceEmbeddings in langchain_community."
            )

        try:
            # Create HuggingFace embeddings wrapper with optimizations
            model_kwargs = dict(kwargs.get('model_kwargs', {}))
            model_kwargs.setdefault('device', device)
            
            # Add memory optimizations for large models (4B+)
            if '4B' in model_name or '8B' in model_name:
                # Reduce batch size for large models
                if '8B' in model_name:
                    default_encode_kwargs['batch_size'] = 4  # Минимальный batch для экономии памяти
                    logger.info("  Reduced batch size to 4 for 8B model")
                elif '4B' in model_name:
                    default_encode_kwargs['batch_size'] = 8
                    logger.info("  Reduced batch size to 8 for 4B model")
                
                # Advanced memory optimizations for large models (from official docs)
                # Use device_map="auto" for automatic offloading to CPU when supported
                if device in ['cuda', 'auto']:
                    supports_device_map = False
                    try:
                        import inspect
                        from sentence_transformers import SentenceTransformer

                        supports_device_map = 'device_map' in inspect.signature(
                            SentenceTransformer.__init__
                        ).parameters
                    except Exception:
                        supports_device_map = False

                    if supports_device_map:
                        model_kwargs['device_map'] = 'auto'  # Автоматический оффлоад на CPU при нехватке VRAM
                        model_kwargs.pop('device', None)
                        logger.info("  Using device_map='auto' for automatic memory management")
                    else:
                        model_kwargs['device'] = device
                        logger.info("  sentence-transformers lacks device_map support; staying on device=%s", device)
                else:
                    model_kwargs['device'] = device
                
                # Use flash_attention_2 for memory efficiency (if available and supported)
                supports_flash_attention = False
                try:
                    import importlib

                    supports_flash_attention = importlib.util.find_spec("flash_attn") is not None
                except Exception:
                    supports_flash_attention = False

                if supports_flash_attention:
                    try:
                        import torch
                        if torch.cuda.is_available() and device in ['cuda', 'auto']:
                            model_kwargs['attn_implementation'] = 'flash_attention_2'
                            logger.info("  Using flash_attention_2 for VRAM optimization")
                    except ImportError:
                        logger.info("  torch not available, using default attention")
                        model_kwargs.setdefault('device', device)
                else:
                    logger.info("  flash_attn package missing; skipping flash attention optimization")
                    model_kwargs.setdefault('device', device)
                
                # Use bfloat16 precision instead of float32 for memory efficiency when supported
                supports_torch_dtype = False
                try:
                    import inspect
                    from sentence_transformers import SentenceTransformer

                    supports_torch_dtype = 'torch_dtype' in inspect.signature(
                        SentenceTransformer.__init__
                    ).parameters
                except Exception:
                    supports_torch_dtype = False

                if supports_torch_dtype:
                    if 'torch_dtype' in model_kwargs:
                        logger.info("  Custom torch_dtype=%s provided; keeping explicit setting", model_kwargs['torch_dtype'])
                    else:
                        try:
                            import torch
                            model_kwargs['torch_dtype'] = torch.bfloat16
                            logger.info("  Defaulting to bfloat16 precision for memory optimization")
                        except Exception:
                            logger.info("  torch not available for dtype tuning; falling back to default precision")
                            model_kwargs.setdefault('device', device)
                else:
                    logger.info("  sentence-transformers lacks torch_dtype support; using default precision")
                    model_kwargs.setdefault('device', device)
            else:
                # For small models, just ensure device is set
                model_kwargs['device'] = device
            
            # Tokenizer kwargs for left padding (important for decoder-based models)
            tokenizer_kwargs = {'padding_side': 'left'}

            hf_extra_kwargs = {
                k: v for k, v in kwargs.items() if k not in ['model_kwargs', 'tokenizer_kwargs']
            }

            self.embeddings = _huggingface_embeddings_cls(
                model_name=model_name,
                model_kwargs=model_kwargs,
                encode_kwargs=default_encode_kwargs,
                **hf_extra_kwargs
            )

            # Ensure tokenizer uses left padding regardless of backend support
            try:
                client = getattr(self.embeddings, "client", None)
                tokenizer = getattr(client, "tokenizer", None)
                if tokenizer and hasattr(tokenizer, "padding_side"):
                    tokenizer.padding_side = tokenizer_kwargs['padding_side']
                    logger.info("  tokenizer padding_side set to 'left' on client tokenizer")
                else:
                    logger.info("  tokenizer padding_side not set (tokenizer missing padding_side attribute)")
            except Exception as tok_err:
                logger.warning(f"  Unable to set tokenizer padding_side on client: {tok_err}")

            logger.info("Qwen3 embeddings loaded successfully")
            logger.info("  HuggingFace backend: %s", _huggingface_source or "unknown")
        except Exception as e:
            logger.error(f"Failed to load Qwen3 model: {e}")
            raise
    
    def _add_instruction(self, text: str, instruction: Optional[str]) -> str:
        """Add instruction prefix to text if provided.
        
        Args:
            text: Input text
            instruction: Instruction prefix
            
        Returns:
            Text with instruction prefix (if provided)
        """
        if instruction:
            return f"{instruction}{text}"
        return text
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed documents for indexing.
        
        Args:
            texts: List of document texts
            
        Returns:
            List of embedding vectors
        """
        # Add document instruction if provided
        if self.document_instruction:
            texts = [self._add_instruction(text, self.document_instruction) for text in texts]
        
        logger.debug(f"Embedding {len(texts)} documents")
        return self.embeddings.embed_documents(texts)
    
    def embed_query(self, text: str) -> List[float]:
        """Embed a query for retrieval.
        
        Args:
            text: Query text
            
        Returns:
            Embedding vector
        """
        # Add query instruction if provided
        text = self._add_instruction(text, self.query_instruction)
        
        logger.debug("Embedding query")
        return self.embeddings.embed_query(text)
    
    @classmethod
    def for_russian_retrieval(
        cls,
        model_name: str = "Qwen/Qwen3-Embedding-4B",
        device: str = "cpu"
    ) -> "Qwen3Embeddings":
        """Create Qwen3 embeddings optimized for Russian document retrieval.
        
        Uses English instructions as recommended by Qwen3 documentation.
        
        Args:
            model_name: Qwen3 model name
            device: Device to run on
            
        Returns:
            Configured Qwen3Embeddings instance
        """
        return cls(
            model_name=model_name,
            device=device,
            query_instruction="Represent this query for retrieving relevant documents: ",
            document_instruction="Represent this document for retrieval: ",
            normalize_embeddings=True
        )
    
    @classmethod
    def for_russian_classification(
        cls,
        model_name: str = "Qwen/Qwen3-Embedding-4B",
        device: str = "cpu"
    ) -> "Qwen3Embeddings":
        """Create Qwen3 embeddings optimized for Russian text classification.
        
        Args:
            model_name: Qwen3 model name
            device: Device to run on
            
        Returns:
            Configured Qwen3Embeddings instance
        """
        return cls(
            model_name=model_name,
            device=device,
            query_instruction="Classify this text: ",
            normalize_embeddings=True
        )
