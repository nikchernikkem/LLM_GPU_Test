"""FRIDA embeddings wrapper for LangChain integration.

FRIDA is a Russian text embedding model based on T5 architecture that uses
task-specific prefixes for optimal performance. This module provides a LangChain-compatible
wrapper that automatically applies the correct prefixes for search tasks.

Reference: https://huggingface.co/ai-forever/FRIDA
"""

from typing import List
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, T5EncoderModel
from langchain.embeddings.base import Embeddings

from src.core.logging import get_logger

logger = get_logger(__name__)


class FRIDAEmbeddings(Embeddings):
    """LangChain-compatible FRIDA embeddings with automatic prefix handling.
    
    FRIDA supports multiple task-specific prefixes:
    - 'search_query:' and 'search_document:' for retrieval tasks
    - 'paraphrase:' for symmetric paraphrasing
    - 'categorize:' for asymmetric matching
    - 'categorize_sentiment:', 'categorize_topic:', 'categorize_entailment:' for classification
    
    For RAG systems, this wrapper automatically uses:
    - 'search_document:' prefix for documents being indexed
    - 'search_query:' prefix for user queries
    
    Example:
        ```python
        embeddings = FRIDAEmbeddings(model_name="ai-forever/FRIDA")
        
        # Embed documents (automatically adds 'search_document:' prefix)
        doc_embeddings = embeddings.embed_documents(["Текст документа 1", "Текст документа 2"])
        
        # Embed query (automatically adds 'search_query:' prefix)
        query_embedding = embeddings.embed_query("Вопрос пользователя")
        ```
    """
    
    def __init__(
        self,
        model_name: str = "ai-forever/FRIDA",
        device: str = "cpu",
        max_length: int = 512,
        pooling_method: str = "cls",
        batch_size: int = 32,
        normalize: bool = True
    ):
        """Initialize FRIDA embeddings.
        
        Args:
            model_name: HuggingFace model name (default: ai-forever/FRIDA)
            device: Device to run on ('cpu', 'cuda', 'mps')
            max_length: Maximum sequence length (FRIDA limit: 512)
            pooling_method: Pooling strategy ('cls' or 'mean'). 'cls' is recommended.
            batch_size: Batch size for encoding
            normalize: Whether to L2-normalize embeddings (recommended for similarity)
        """
        self.model_name = model_name
        self.device = device
        self.max_length = max_length
        self.pooling_method = pooling_method
        self.batch_size = batch_size
        self.normalize = normalize
        
        logger.info(f"Initializing FRIDA embeddings: {model_name}")
        logger.info(f"  Device: {device}")
        logger.info(f"  Max length: {max_length}")
        logger.info(f"  Pooling: {pooling_method}")
        
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = T5EncoderModel.from_pretrained(model_name)
            self.model.to(device)
            self.model.eval()
            logger.info("FRIDA model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load FRIDA model: {e}")
            raise
    
    def _pool(self, hidden_state: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Apply pooling to hidden states.
        
        Args:
            hidden_state: Model outputs [batch_size, seq_len, hidden_dim]
            mask: Attention mask [batch_size, seq_len]
            
        Returns:
            Pooled embeddings [batch_size, hidden_dim]
        """
        if self.pooling_method == "mean":
            # Mean pooling with attention mask
            s = torch.sum(hidden_state * mask.unsqueeze(-1).float(), dim=1)
            d = mask.sum(axis=1, keepdim=True).float()
            return s / d
        elif self.pooling_method == "cls":
            # CLS token (first token)
            return hidden_state[:, 0]
        else:
            raise ValueError(f"Unknown pooling method: {self.pooling_method}")
    
    def _encode(self, texts: List[str], prefix: str = "") -> List[List[float]]:
        """Encode texts with optional prefix.
        
        Args:
            texts: List of texts to encode
            prefix: Task-specific prefix to prepend to each text
            
        Returns:
            List of embedding vectors
        """
        # Add prefix if provided
        if prefix:
            texts = [f"{prefix}{text}" for text in texts]
        
        all_embeddings = []
        
        # Process in batches
        for i in range(0, len(texts), self.batch_size):
            batch_texts = texts[i:i + self.batch_size]
            
            # Tokenize
            tokenized = self.tokenizer(
                batch_texts,
                max_length=self.max_length,
                padding=True,
                truncation=True,
                return_tensors="pt"
            )
            
            # Move to device
            tokenized = {k: v.to(self.device) for k, v in tokenized.items()}
            
            # Forward pass
            with torch.no_grad():
                outputs = self.model(**tokenized)
            
            # Pool
            embeddings = self._pool(
                outputs.last_hidden_state,
                tokenized["attention_mask"]
            )
            
            # Normalize if requested
            if self.normalize:
                embeddings = F.normalize(embeddings, p=2, dim=1)
            
            # Convert to list
            all_embeddings.extend(embeddings.cpu().tolist())
        
        return all_embeddings
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed documents for indexing (uses 'search_document:' prefix).
        
        Args:
            texts: List of document texts
            
        Returns:
            List of embedding vectors
        """
        logger.debug(f"Embedding {len(texts)} documents with 'search_document:' prefix")
        return self._encode(texts, prefix="search_document: ")
    
    def embed_query(self, text: str) -> List[float]:
        """Embed a query for retrieval (uses 'search_query:' prefix).
        
        Args:
            text: Query text
            
        Returns:
            Embedding vector
        """
        logger.debug(f"Embedding query with 'search_query:' prefix")
        return self._encode([text], prefix="search_query: ")[0]
    
    def embed_with_prefix(self, texts: List[str], prefix: str) -> List[List[float]]:
        """Embed texts with a custom prefix.
        
        This allows using other FRIDA prefixes for specific tasks:
        - 'paraphrase:' for symmetric paraphrasing
        - 'categorize:' for document categorization
        - 'categorize_sentiment:' for sentiment tasks
        - 'categorize_topic:' for topic grouping
        - 'categorize_entailment:' for NLI tasks
        
        Args:
            texts: List of texts
            prefix: Custom prefix (should end with ': ')
            
        Returns:
            List of embedding vectors
        """
        if prefix and not prefix.endswith(": "):
            logger.warning(f"Prefix '{prefix}' doesn't end with ': '. Consider using format 'prefix: '")
        
        return self._encode(texts, prefix=prefix)

