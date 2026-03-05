"""Giga-Embeddings-instruct wrapper for LangChain integration.

Giga-Embeddings-instruct is a Russian-optimized instruction-following embedding model
based on BERT architecture. It's specifically designed for Russian language tasks and
supports instruction-aware encoding for better task-specific performance.

Key features:
- Optimized for Russian language
- Instruction-aware (similar to E5/BGE-instruct models)
- 768-dimensional embeddings (BERT-base)
- Task-specific instructions improve performance
- Good balance of quality and speed

Reference: https://huggingface.co/ai-sage/Giga-Embeddings-instruct
Based on: rubert-base-cased architecture
"""

from typing import List, Optional
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel
from langchain.embeddings.base import Embeddings

from src.core.logging import get_logger

logger = get_logger(__name__)


class GigaEmbeddings(Embeddings):
    """LangChain-compatible Giga-Embeddings-instruct with instruction support.
    
    Giga-Embeddings-instruct follows the instruction-aware paradigm where you can
    provide task-specific instructions to improve embedding quality. Similar to
    E5-instruct and BGE-instruct models.
    
    Default instructions for retrieval tasks (official format):
    - Query: "Instruct: Дан вопрос, необходимо найти абзац текста с ответом\nQuery: "
    - Document: "" (no instruction needed for documents)
    
    Example:
        ```python
        # Basic usage (automatic Russian retrieval instructions)
        embeddings = GigaEmbeddings.for_retrieval()
        
        # Embed documents
        doc_embeddings = embeddings.embed_documents([
            "Текст документа 1",
            "Текст документа 2"
        ])
        
        # Embed query
        query_embedding = embeddings.embed_query("Поисковый запрос")
        
        # Custom instructions
        embeddings = GigaEmbeddings(
            query_instruction="Классифицируй этот текст: ",
            document_instruction=""
        )
        ```
    """
    
    # Default instructions (Russian, as model is Russian-optimized)
    # Format: 'Instruct: {task_description}\nQuery: {query}'
    # According to official documentation: https://huggingface.co/ai-sage/Giga-Embeddings-instruct
    DEFAULT_QUERY_INSTRUCTION = "Instruct: Дан вопрос, необходимо найти абзац текста с ответом\nQuery: "
    DEFAULT_DOCUMENT_INSTRUCTION = ""  # No instruction needed for documents per official docs
    
    def __init__(
        self,
        model_name: str = "ai-sage/Giga-Embeddings-instruct",
        device: str = "cpu",
        max_length: int = 512,
        pooling_method: str = "mean",
        batch_size: int = 8,
        normalize: bool = True,
        query_instruction: Optional[str] = DEFAULT_QUERY_INSTRUCTION,
        document_instruction: Optional[str] = DEFAULT_DOCUMENT_INSTRUCTION,
    ):
        """Initialize Giga-Embeddings-instruct.
        
        Args:
            model_name: HuggingFace model name (default: ai-sage/Giga-Embeddings-instruct)
            device: Device to run on ('cpu', 'cuda', 'mps')
            max_length: Maximum sequence length (BERT limit: 512)
            pooling_method: Pooling strategy ('mean' or 'cls'). 'mean' is recommended.
            batch_size: Batch size for encoding
            normalize: Whether to L2-normalize embeddings (recommended for similarity)
            query_instruction: Instruction prefix for queries. Set to None to disable.
            document_instruction: Instruction prefix for documents. Set to None to disable.
        """
        self.model_name = model_name
        self.device = device
        self.max_length = max_length
        self.pooling_method = pooling_method
        self.batch_size = batch_size
        self.normalize = normalize
        self.query_instruction = query_instruction
        self.document_instruction = document_instruction
        
        logger.info(f"Initializing Giga-Embeddings-instruct: {model_name}")
        logger.info(f"  Device: {device}")
        logger.info(f"  Max length: {max_length}")
        logger.info(f"  Pooling: {pooling_method}")
        logger.info(f"  Normalize: {normalize}")
        if query_instruction:
            logger.info(f"  Query instruction: '{query_instruction[:50]}...'")
        if document_instruction:
            logger.info(f"  Document instruction: '{document_instruction[:50]}...'")
        
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
            self.model = AutoModel.from_pretrained(model_name, trust_remote_code=True)
            self.model.to(device)
            self.model.eval()
            logger.info("Giga-Embeddings model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load Giga-Embeddings model: {e}")
            raise
    
    def _mean_pooling(self, model_output: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Mean pooling with attention mask.
        
        Args:
            model_output: Model outputs [batch_size, seq_len, hidden_dim]
            attention_mask: Attention mask [batch_size, seq_len]
            
        Returns:
            Pooled embeddings [batch_size, hidden_dim]
        """
        token_embeddings = model_output[0]  # First element of model_output contains all token embeddings
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
        sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
        return sum_embeddings / sum_mask
    
    def _cls_pooling(self, model_output: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """CLS token pooling.
        
        Args:
            model_output: Model outputs [batch_size, seq_len, hidden_dim]
            attention_mask: Attention mask [batch_size, seq_len]
            
        Returns:
            Pooled embeddings [batch_size, hidden_dim]
        """
        return model_output[0][:, 0]
    
    def _pool(self, model_output: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Apply pooling to model outputs.
        
        Args:
            model_output: Model outputs
            attention_mask: Attention mask
            
        Returns:
            Pooled embeddings
        """
        if self.pooling_method == "mean":
            return self._mean_pooling(model_output, attention_mask)
        elif self.pooling_method == "cls":
            return self._cls_pooling(model_output, attention_mask)
        else:
            raise ValueError(f"Unknown pooling method: {self.pooling_method}")
    
    def _add_instruction(self, text: str, instruction: Optional[str]) -> str:
        """Add instruction prefix to text.
        
        Args:
            text: Input text
            instruction: Instruction prefix
            
        Returns:
            Text with instruction (if provided)
        """
        if instruction:
            return f"{instruction}{text}"
        return text
    
    def _encode(self, texts: List[str], instruction: Optional[str] = None) -> List[List[float]]:
        """Encode texts with optional instruction.
        
        Args:
            texts: List of texts to encode
            instruction: Optional instruction prefix
            
        Returns:
            List of embedding vectors
        """
        # Add instruction if provided
        if instruction:
            texts = [self._add_instruction(text, instruction) for text in texts]
        
        all_embeddings = []
        
        # Process in batches
        for i in range(0, len(texts), self.batch_size):
            batch_texts = texts[i:i + self.batch_size]
            
            # Tokenize
            encoded_input = self.tokenizer(
                batch_texts,
                max_length=self.max_length,
                padding=True,
                truncation=True,
                return_tensors="pt"
            )
            
            # Move to device
            encoded_input = {k: v.to(self.device) for k, v in encoded_input.items()}
            
            # Forward pass
            with torch.no_grad():
                model_output = self.model(**encoded_input)
            
            # Pool
            embeddings = self._pool(model_output, encoded_input["attention_mask"])
            
            # Normalize if requested
            if self.normalize:
                embeddings = F.normalize(embeddings, p=2, dim=1)
            
            # Convert to list
            all_embeddings.extend(embeddings.cpu().tolist())
        
        return all_embeddings
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed documents for indexing.
        
        Automatically adds document instruction if configured.
        
        Args:
            texts: List of document texts
            
        Returns:
            List of embedding vectors
        """
        logger.debug(f"Embedding {len(texts)} documents")
        if self.document_instruction:
            logger.debug(f"Using document instruction: '{self.document_instruction[:50]}...'")
        return self._encode(texts, instruction=self.document_instruction)
    
    def embed_query(self, text: str) -> List[float]:
        """Embed a query for retrieval.
        
        Automatically adds query instruction if configured.
        
        Args:
            text: Query text
            
        Returns:
            Embedding vector
        """
        logger.debug("Embedding query")
        if self.query_instruction:
            logger.debug(f"Using query instruction: '{self.query_instruction[:50]}...'")
        return self._encode([text], instruction=self.query_instruction)[0]
    
    def embed_with_instruction(
        self,
        texts: List[str],
        instruction: str
    ) -> List[List[float]]:
        """Embed texts with a custom instruction.
        
        Use this for task-specific embeddings:
        - Classification: "Классифицируй этот текст: "
        - Clustering: "Сгруппируй похожие документы: "
        - Semantic similarity: "Оцени семантическую схожесть: "
        
        Args:
            texts: List of texts
            instruction: Custom instruction
            
        Returns:
            List of embedding vectors
        """
        return self._encode(texts, instruction=instruction)
    
    @classmethod
    def for_retrieval(
        cls,
        model_name: str = "ai-sage/Giga-Embeddings-instruct",
        device: str = "cpu",
        normalize: bool = True
    ) -> "GigaEmbeddings":
        """Create Giga-Embeddings optimized for Russian document retrieval.
        
        Uses default Russian instructions for query and document encoding.
        
        Args:
            model_name: Model name
            device: Device to run on
            normalize: Whether to normalize embeddings
            
        Returns:
            Configured GigaEmbeddings instance
        """
        return cls(
            model_name=model_name,
            device=device,
            normalize=normalize,
            query_instruction=cls.DEFAULT_QUERY_INSTRUCTION,
            document_instruction=cls.DEFAULT_DOCUMENT_INSTRUCTION,
        )
    
    @classmethod
    def for_classification(
        cls,
        model_name: str = "ai-sage/Giga-Embeddings-instruct",
        device: str = "cpu",
        normalize: bool = True
    ) -> "GigaEmbeddings":
        """Create Giga-Embeddings optimized for text classification.
        
        Args:
            model_name: Model name
            device: Device to run on
            normalize: Whether to normalize embeddings
            
        Returns:
            Configured GigaEmbeddings instance
        """
        return cls(
            model_name=model_name,
            device=device,
            normalize=normalize,
            query_instruction="Классифицируй этот текст: ",
            document_instruction=None,
        )
    
    @classmethod
    def without_instructions(
        cls,
        model_name: str = "ai-sage/Giga-Embeddings-instruct",
        device: str = "cpu",
        normalize: bool = True
    ) -> "GigaEmbeddings":
        """Create Giga-Embeddings without any instructions.
        
        Use this if you want to provide raw text without instructions.
        
        Args:
            model_name: Model name
            device: Device to run on
            normalize: Whether to normalize embeddings
            
        Returns:
            Configured GigaEmbeddings instance
        """
        return cls(
            model_name=model_name,
            device=device,
            normalize=normalize,
            query_instruction=None,
            document_instruction=None,
        )
