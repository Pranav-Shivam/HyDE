"""
Budgeted RAG Pipeline for 3-facet workflow (Essence / Systems / Application)

Features:
- Facet router (heuristic)
- Pooling of provided chunks (15 chunks: 5 per facet)
- Multi-signal scoring: dense embeddings + BM25-style sparse signal fused with RRF
- Cross-encoder reranking (sentence-transformers CrossEncoder)
- Budgeted selection with diversity (MMR-style penalty + greedy knapsack)
- Two-stage compression: cheap extractive compression (sentence scoring) + LLM compression
- FiD-style micro-batching: produce batch-level notes then fuse into final answer
- Self-verification with a single targeted retrieval hop (if needed)

Dependencies:
    pip install sentence-transformers scikit-learn numpy openai rank_bm25 tiktoken python-dotenv

Usage:
    - Set OPENAI_API_KEY in environment.
    - Import and call `RAGPipeline.run(user_query, essence, systems, app)`

This is a single-file reference implementation designed to be clear and practical.
"""

import os
import math
import re
from dataclasses import dataclass
from typing import List, Dict, Any, Optional, Tuple, Union
from pathlib import Path
import json

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer, CrossEncoder
import torch
from rank_bm25 import BM25Okapi
from loguru import logger
from dotenv import load_dotenv
import time

# Optional tiktoken for accurate token estimation
try:
    import tiktoken
    TIKTOKEN_AVAILABLE = True
except ImportError:
    tiktoken = None
    TIKTOKEN_AVAILABLE = False

# Load environment variables
load_dotenv()


# ---------------------------
# Custom Exceptions
# ---------------------------
class RAGPipelineError(Exception):
    """Base exception for RAG pipeline errors."""
    pass


class ConfigurationError(RAGPipelineError):
    """Raised when configuration is invalid or missing."""
    pass


class ScoringError(RAGPipelineError):
    """Raised when scoring fails."""
    pass


class CompressionError(RAGPipelineError):
    """Raised when compression fails."""
    pass


class LLMServiceError(RAGPipelineError):
    """Raised when LLM service fails."""
    pass


# ---------------------------
# Configuration
# ---------------------------
@dataclass
class RAGConfig:
    """Configuration for the RAG pipeline using environment variables."""

    # Model configuration
    embedding_model_name: str = os.getenv("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2")
    reranker_model_name: str = os.getenv("RERANKER_MODEL_NAME", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    llm_model: str = os.getenv("RAG_LLM_MODEL", "gpt-4o-mini")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "llama3.1:8b-instruct-q4_K_M")
    model_approach: str = os.getenv("MODEL_APPROACH", "ollama")
    # OpenAI configuration
    openai_api_key: Optional[str] = os.getenv("OPENAI_API_KEY")

    # Pipeline hyperparameters
    candidate_pool: int = int(os.getenv("CANDIDATE_POOL", "50"))
    rerank_topn: int = int(os.getenv("RERANK_TOPN", "20"))
    evidence_target_ratio: float = float(os.getenv("EVIDENCE_TARGET_RATIO", "0.45"))
    context_tokens: int = int(os.getenv("CONTEXT_TOKENS", "8192"))
    max_compressed_per_item: int = int(os.getenv("MAX_COMPRESSED_PER_ITEM", "120"))
    batch_size: int = int(os.getenv("BATCH_SIZE", "4"))
    mmr_lambda: float = float(os.getenv("MMR_LAMBDA", "0.6"))

    # Value weights for selection
    relevance_weight: float = float(os.getenv("RELEVANCE_WEIGHT", "0.6"))
    novelty_weight: float = float(os.getenv("NOVELTY_WEIGHT", "0.3"))
    authority_weight: float = float(os.getenv("AUTHORITY_WEIGHT", "0.1"))

    # GPU configuration
    gpu_memory_fraction: float = float(os.getenv("GPU_MEMORY_FRACTION", "0.8"))
    enable_cudnn_benchmark: bool = os.getenv("ENABLE_CUDNN_BENCHMARK", "true").lower() == "true"

    def __post_init__(self):
        """Validate configuration after initialization."""
        # Only require OpenAI API key if using openai model approach
        if self.model_approach == "openai" and not self.openai_api_key:
            raise ConfigurationError("OPENAI_API_KEY environment variable is required when using OpenAI")

        if not (0 <= self.evidence_target_ratio <= 1):
            raise ConfigurationError("EVIDENCE_TARGET_RATIO must be between 0 and 1")

        if not (0 <= self.mmr_lambda <= 1):
            raise ConfigurationError("MMR_LAMBDA must be between 0 and 1")

        weight_sum = self.relevance_weight + self.novelty_weight + self.authority_weight
        if not math.isclose(weight_sum, 1.0, abs_tol=1e-6):
            raise ConfigurationError("Value weights must sum to 1.0")

    @property
    def value_weights(self) -> Dict[str, float]:
        """Get value weights as a dictionary."""
        return {
            "relevance": self.relevance_weight,
            "novelty": self.novelty_weight,
            "authority": self.authority_weight
        }


# ---------------------------
# GPU Configuration
# ---------------------------
class GPUManager:
    """Manages GPU device configuration and memory management."""

    def __init__(self, config: RAGConfig):
        self.config = config
        self.device = self._get_device()

    def _get_device(self) -> torch.device:
        """Get the best available device for computation."""
        if torch.cuda.is_available():
            device = torch.device("cuda")
            logger.info(f"Using GPU: {torch.cuda.get_device_name(0)}")
            logger.info(f"CUDA version: {torch.version.cuda}")
            logger.info(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

            # Configure GPU settings
            torch.cuda.set_per_process_memory_fraction(self.config.gpu_memory_fraction)
            if self.config.enable_cudnn_benchmark:
                torch.backends.cudnn.benchmark = True

            return device
        else:
            device = torch.device("cpu")
            logger.info("Using CPU for computation")
            return device

    def clear_cache(self) -> None:
        """Clear GPU cache to free memory."""
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            logger.debug("GPU cache cleared")


# Global configuration and GPU manager
config = RAGConfig()
gpu_manager = GPUManager(config)

# ---------------------------
# Utils
# ---------------------------
class TokenEstimator:
    """Handles token estimation with fallback mechanisms."""

    def __init__(self, config: RAGConfig):
        self.config = config
        self._encoder = None
        self._setup_encoder()

    def _setup_encoder(self) -> None:
        """Setup tiktoken encoder if available."""
        if TIKTOKEN_AVAILABLE:
            try:
                self._encoder = tiktoken.encoding_for_model(self.config.llm_model)
                logger.debug(f"Using tiktoken encoder for model: {self.config.llm_model}")
            except Exception as e:
                logger.warning(f"Failed to get encoder for {self.config.llm_model}, using fallback: {e}")
                self._encoder = tiktoken.get_encoding("cl100k_base")
        else:
            logger.warning("tiktoken not available, using character-based estimation")

    def estimate(self, text: str) -> int:
        """Estimate tokens for text. Use tiktoken if available, else fallback heuristic."""
        if self._encoder:
            try:
                return len(self._encoder.encode(text))
            except Exception as e:
                logger.warning(f"Token encoding failed, using fallback: {e}")

        # fallback: assume ~4 chars per token
        return max(1, int(len(text) / 4))


def normalize_text(text: str) -> str:
    """Normalize text by collapsing whitespace."""
    if not isinstance(text, str):
        raise ValueError("Input must be a string")
    return " ".join(text.split())


# Global token estimator
token_estimator = TokenEstimator(config)

# ---------------------------
# Facet Router
# ---------------------------
class FacetRouter:
    """Routes queries to appropriate facets using heuristic rules."""

    # Keywords for each facet
    ESSENCE_KEYWORDS = ["why", "essence", "principle", "concept", "explain", "theory", "foundation"]
    APPLICATION_KEYWORDS = ["how", "implement", "deploy", "build", "steps", "example", "usage", "practice"]
    SYSTEMS_KEYWORDS = ["architecture", "interaction", "system", "dependency", "design", "structure", "framework"]

    def __init__(self, config: RAGConfig):
        self.config = config

    def route(self, query: str) -> Dict[str, float]:
        """
        Return budget fractions per facet based on query analysis.

        Args:
            query: The user's query string

        Returns:
            Dictionary mapping facet names to budget weights (summing to 1.0)
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string")

        q = query.lower().strip()
        budgets = {"essence": 1.0, "systems": 1.0, "application": 1.0}

        # Apply routing heuristics
        if self._matches_keywords(q, self.ESSENCE_KEYWORDS):
            budgets = {"essence": 1.6, "systems": 1.0, "application": 0.8}
            logger.debug("Routed to essence facet based on keywords")
        elif self._matches_keywords(q, self.APPLICATION_KEYWORDS):
            budgets = {"essence": 0.8, "systems": 1.0, "application": 1.6}
            logger.debug("Routed to application facet based on keywords")
        elif self._matches_keywords(q, self.SYSTEMS_KEYWORDS):
            budgets = {"essence": 0.8, "systems": 1.6, "application": 1.0}
            logger.debug("Routed to systems facet based on keywords")

        # Normalize to sum to 1.0
        total = sum(budgets.values())
        if total == 0:
            # Fallback to equal distribution
            return {k: 1.0 / len(budgets) for k in budgets.keys()}

        normalized_budgets = {k: v / total for k, v in budgets.items()}

        # Validate normalization
        if not math.isclose(sum(normalized_budgets.values()), 1.0, abs_tol=1e-6):
            raise ValueError("Budget normalization failed")

        return normalized_budgets

    def _matches_keywords(self, query: str, keywords: List[str]) -> bool:
        """Check if query contains any of the specified keywords."""
        return any(keyword in query for keyword in keywords)

# ---------------------------
# Data Models
# ---------------------------
@dataclass
class Chunk:
    """Represents a text chunk with metadata."""
    facet: str
    id: str
    text: str
    source_score: float = 1.0
    compressed: Optional[str] = None

    def __post_init__(self):
        """Validate chunk data."""
        if not self.facet or not self.id or not self.text:
            raise ValueError("Chunk must have facet, id, and text")
        if not isinstance(self.source_score, (int, float)) or self.source_score < 0:
            raise ValueError("Source score must be a non-negative number")


@dataclass
class ScoredChunk:
    """Represents a chunk with scoring information."""
    chunk: Chunk
    emb_sim: float = 0.0
    bm25: float = 0.0
    rrf: float = 0.0
    rerank: float = 0.0
    value: float = 0.0

    @property
    def facet(self) -> str:
        return self.chunk.facet

    @property
    def id(self) -> str:
        return self.chunk.id

    @property
    def text(self) -> str:
        return self.chunk.text


# ---------------------------
# Pooling / Preprocessing
# ---------------------------
class ChunkPooler:
    """Handles pooling and preprocessing of text chunks."""

    def __init__(self, config: RAGConfig):
        self.config = config

    def pool_chunks(self, essence: List[str], systems: List[str], application: List[str]) -> List[Chunk]:
        """
        Pool chunks from different facets into a unified collection.

        Args:
            essence: List of essence facet texts
            systems: List of systems facet texts
            application: List of application facet texts

        Returns:
            List of Chunk objects
        """
        all_chunks = []

        facet_groups = [
            ("essence", essence),
            ("systems", systems),
            ("application", application)
        ]

        for facet_name, group in facet_groups:
            if not isinstance(group, list):
                raise ValueError(f"{facet_name} must be a list of strings")

            for idx, txt in enumerate(group, start=1):
                if not isinstance(txt, str):
                    raise ValueError(f"All {facet_name} items must be strings")

                text = normalize_text(txt)
                if not text:
                    logger.warning(f"Empty text found in {facet_name} facet, skipping")
                    continue

                chunk = Chunk(
                    facet=facet_name,
                    id=f"{facet_name}_{idx}",
                    text=text,
                    source_score=1.0
                )
                all_chunks.append(chunk)

        logger.info(f"Created pool of {len(all_chunks)} chunks from {len(facet_groups)} facets")
        return all_chunks


# ---------------------------
# BM25 Service
# ---------------------------
class BM25Service:
    """Handles BM25 indexing and scoring."""

    def __init__(self, config: RAGConfig):
        self.config = config

    def build_index(self, chunks: List[Chunk]) -> BM25Okapi:
        """Build BM25 index from chunks."""
        if not chunks:
            raise ValueError("Cannot build BM25 index from empty chunk list")

        try:
            tokenized = [chunk.text.split() for chunk in chunks]
            bm25 = BM25Okapi(tokenized)
            logger.debug(f"Built BM25 index with {len(chunks)} documents")
            return bm25
        except Exception as e:
            raise ScoringError(f"Failed to build BM25 index: {e}") from e

    def score(self, bm25: BM25Okapi, query: str, chunks: List[Chunk]) -> List[float]:
        """Score chunks using BM25."""
        if not query.strip():
            raise ValueError("Query cannot be empty")

        try:
            query_terms = query.split()
            scores = bm25.get_scores(query_terms)
            return scores.tolist()
        except Exception as e:
            raise ScoringError(f"Failed to score with BM25: {e}") from e

# ---------------------------
# Scoring Services
# ---------------------------
class EmbeddingService:
    """Handles text embedding operations."""

    def __init__(self, config: RAGConfig, gpu_manager: GPUManager):
        self.config = config
        self.gpu_manager = gpu_manager
        self._embedder = None

    def _get_embedder(self) -> SentenceTransformer:
        """Lazy loading of embedding model."""
        if self._embedder is None:
            logger.info(f"Loading embedding model: {self.config.embedding_model_name}")
            try:
                self._embedder = SentenceTransformer(
                    self.config.embedding_model_name,
                    device=self.gpu_manager.device
                )
                logger.info("Embedding model loaded successfully")
            except Exception as e:
                raise ScoringError(f"Failed to load embedding model: {e}") from e
        return self._embedder

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """Embed a list of texts."""
        if not texts:
            raise ValueError("Cannot embed empty text list")

        embedder = self._get_embedder()

        # Use batch processing for better GPU utilization
        batch_size = 32 if self.gpu_manager.device.type == "cuda" else 16

        try:
            embeddings = embedder.encode(
                texts,
                show_progress_bar=False,
                batch_size=batch_size
            )
            return np.asarray(embeddings)
        except Exception as e:
            raise ScoringError(f"Failed to embed texts: {e}") from e

    def compute_similarity(self, query_embedding: np.ndarray, chunk_embeddings: np.ndarray) -> np.ndarray:
        """Compute cosine similarity between query and chunks."""
        try:
            similarities = cosine_similarity([query_embedding], chunk_embeddings)[0]
            return similarities
        except Exception as e:
            raise ScoringError(f"Failed to compute similarities: {e}") from e


class CrossEncoderService:
    """Handles cross-encoder reranking."""

    def __init__(self, config: RAGConfig, gpu_manager: GPUManager):
        self.config = config
        self.gpu_manager = gpu_manager
        self._reranker = None

    def _get_reranker(self) -> CrossEncoder:
        """Lazy loading of cross-encoder model."""
        if self._reranker is None:
            logger.info(f"Loading cross-encoder reranker: {self.config.reranker_model_name}")
            try:
                self._reranker = CrossEncoder(
                    self.config.reranker_model_name,
                    device=self.gpu_manager.device
                )
                logger.info("Cross-encoder loaded successfully")
            except Exception as e:
                raise ScoringError(f"Failed to load cross-encoder: {e}") from e
        return self._reranker

    def rerank(self, query: str, texts: List[str]) -> np.ndarray:
        """Rerank texts using cross-encoder."""
        if not query.strip():
            raise ValueError("Query cannot be empty")
        if not texts:
            raise ValueError("Cannot rerank empty text list")

        reranker = self._get_reranker()
        pairs = [(query, text) for text in texts]

        try:
            logger.debug(f"Running cross-encoder rerank on {len(pairs)} candidates")
            scores = reranker.predict(pairs)
            return np.array(scores)
        except Exception as e:
            raise ScoringError(f"Failed to rerank with cross-encoder: {e}") from e


class ScoreFusionService:
    """Handles score fusion using RRF (Reciprocal Rank Fusion)."""

    def __init__(self, config: RAGConfig):
        self.config = config

    def fuse_scores(self, emb_scores: np.ndarray, bm25_scores: np.ndarray) -> np.ndarray:
        """Fuse embedding and BM25 scores using RRF."""
        try:
            # Compute ranks (higher score => lower rank)
            emb_ranks = np.argsort(np.argsort(-emb_scores))
            bm25_ranks = np.argsort(np.argsort(-np.array(bm25_scores)))

            # Convert ranks to RRF scores: 1/(rank+1)
            rrf_scores = np.array([1.0 / (r + 1.0) for r in emb_ranks]) + \
                        np.array([1.0 / (r + 1.0) for r in bm25_ranks])

            return rrf_scores
        except Exception as e:
            raise ScoringError(f"Failed to fuse scores: {e}") from e


class ScoringService:
    """Main scoring service that coordinates all scoring operations."""

    def __init__(self, config: RAGConfig, gpu_manager: GPUManager):
        self.config = config
        self.gpu_manager = gpu_manager
        self.embedding_service = EmbeddingService(config, gpu_manager)
        self.cross_encoder_service = CrossEncoderService(config, gpu_manager)
        self.score_fusion_service = ScoreFusionService(config)
        self.bm25_service = BM25Service(config)

    def score_chunks(self, query: str, chunks: List[Chunk]) -> List[ScoredChunk]:
        """
        Score chunks using multiple signals and return ScoredChunk objects.

        Args:
            query: The search query
            chunks: List of Chunk objects to score

        Returns:
            List of ScoredChunk objects with all scoring signals
        """
        if not query.strip():
            raise ValueError("Query cannot be empty")
        if not chunks:
            return []

        logger.info(f"Scoring {len(chunks)} chunks for query: {query[:50]}...")

        texts = [chunk.text for chunk in chunks]

        # Get embeddings and compute similarities
        query_embedding = self.embedding_service.embed_texts([query])[0]
        chunk_embeddings = self.embedding_service.embed_texts(texts)
        emb_similarities = self.embedding_service.compute_similarity(query_embedding, chunk_embeddings)

        # BM25 scoring
        bm25_index = self.bm25_service.build_index(chunks)
        bm25_scores = self.bm25_service.score(bm25_index, query, chunks)

        # RRF fusion
        rrf_scores = self.score_fusion_service.fuse_scores(emb_similarities, bm25_scores)

        # Cross-encoder reranking
        rerank_scores = self.cross_encoder_service.rerank(query, texts)

        # Create ScoredChunk objects
        scored_chunks = []
        for i, chunk in enumerate(chunks):
            scored_chunk = ScoredChunk(
                chunk=chunk,
                emb_sim=float(emb_similarities[i]),
                bm25=float(bm25_scores[i]),
                rrf=float(rrf_scores[i]),
                rerank=float(rerank_scores[i])
            )
            scored_chunks.append(scored_chunk)

        logger.info(f"Completed scoring for {len(scored_chunks)} chunks")
        return scored_chunks

# ---------------------------
# Selection and Normalization Services
# ---------------------------
class ScoreNormalizer:
    """Handles score normalization operations."""

    @staticmethod
    def normalize_scores(scored_chunks: List[ScoredChunk], key: str) -> None:
        """
        Normalize scores in-place for a given key.

        Args:
            scored_chunks: List of ScoredChunk objects
            key: The score attribute to normalize (e.g., 'rerank', 'rrf', 'emb_sim')
        """
        if not scored_chunks:
            return

        # Extract values
        values = []
        for chunk in scored_chunks:
            if hasattr(chunk, key):
                values.append(getattr(chunk, key))
            else:
                values.append(0.0)

        vals = np.array(values, dtype=float)

        # Handle edge case where all values are the same
        if vals.max() == vals.min():
            for chunk in scored_chunks:
                setattr(chunk, f"{key}_norm", 0.0)
            return

        # Min-max normalization
        mn, mx = vals.min(), vals.max()
        for chunk, v in zip(scored_chunks, vals):
            normalized_value = float((v - mn) / (mx - mn))
            setattr(chunk, f"{key}_norm", normalized_value)

class ChunkSelector:
    """Handles chunk selection using MMR (Maximal Marginal Relevance) with budget constraints."""

    def __init__(self, config: RAGConfig, gpu_manager: GPUManager, token_estimator: TokenEstimator):
        self.config = config
        self.gpu_manager = gpu_manager
        self.token_estimator = token_estimator
        self.score_normalizer = ScoreNormalizer()
        self._embedder = None

    def _get_embedder(self) -> SentenceTransformer:
        """Lazy loading of embedder for novelty calculations."""
        if self._embedder is None:
            try:
                self._embedder = SentenceTransformer(
                    self.config.embedding_model_name,
                    device=self.gpu_manager.device
                )
                logger.debug("Loaded embedder for chunk selection")
            except Exception as e:
                raise ScoringError(f"Failed to load embedder for selection: {e}") from e
        return self._embedder

    def select_chunks(self, scored_chunks: List[ScoredChunk], token_budget: int) -> List[ScoredChunk]:
        """
        Select chunks using MMR with budget constraints.

        Args:
            scored_chunks: List of ScoredChunk objects to select from
            token_budget: Maximum token budget for selection

        Returns:
            List of selected ScoredChunk objects
        """
        if not scored_chunks:
            return []

        if token_budget <= 0:
            raise ValueError("Token budget must be positive")

        logger.info(f"Selecting chunks from {len(scored_chunks)} candidates with token budget {token_budget}")

        # Normalize scores
        self.score_normalizer.normalize_scores(scored_chunks, "rerank")
        self.score_normalizer.normalize_scores(scored_chunks, "rrf")
        self.score_normalizer.normalize_scores(scored_chunks, "emb_sim")

        # Compute value scores
        for chunk in scored_chunks:
            relevance = getattr(chunk, 'rerank_norm', 0.0)
            authority = chunk.chunk.source_score
            chunk.value = (self.config.relevance_weight * relevance +
                          self.config.authority_weight * authority)

        # Precompute embeddings for novelty checks
        texts = [chunk.text for chunk in scored_chunks]
        embedder = self._get_embedder()
        batch_size = 32 if self.gpu_manager.device.type == "cuda" else 16
        embeds = embedder.encode(texts, show_progress_bar=False, batch_size=batch_size)

        # Create mapping for reliable embedding lookup
        text_to_idx = {text: idx for idx, text in enumerate(texts)}

        selected = []
        selected_embs = []
        remaining = sorted(scored_chunks, key=lambda x: x.value, reverse=True)

        used_tokens = 0

        # Iterative greedy selection with diversity penalty
        while remaining and used_tokens < token_budget:
            best_idx = None
            best_score = -1e9

            for idx, cand in enumerate(remaining):
                # Estimate token cost
                est_cost = self.token_estimator.estimate(cand.text)

                # Calculate novelty penalty
                if not selected_embs:
                    novelty = 1.0
                else:
                    sims = cosine_similarity([embeds[text_to_idx[cand.text]]], np.vstack(selected_embs))[0]
                    max_sim = float(np.max(sims))
                    novelty = 1.0 - max_sim

                # MMR score: balance relevance and novelty
                value = getattr(cand, 'value', 0.0)
                mmr_score = (value * self.config.mmr_lambda +
                           (1 - self.config.mmr_lambda) * novelty) / max(1, est_cost)

                if mmr_score > best_score:
                    best_score = mmr_score
                    best_idx = idx

            if best_idx is None:
                break

            # Select the best candidate
            pick = remaining.pop(best_idx)
            pick_cost = self.token_estimator.estimate(pick.text)

            # Check budget constraint
            if used_tokens + pick_cost > token_budget and selected:
                # If this would overflow and we already have selections, stop
                break

            selected.append(pick)
            selected_embs.append(embeds[text_to_idx[pick.text]])
            used_tokens += pick_cost

        logger.info(f"Selected {len(selected)} chunks using {used_tokens} tokens")
        return selected

# ---------------------------
# Compression Services
# ---------------------------
class ExtractiveCompressor:
    """Handles extractive compression using sentence similarity to query."""

    SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

    def __init__(self, config: RAGConfig, gpu_manager: GPUManager):
        self.config = config
        self.gpu_manager = gpu_manager
        self._embedder = None

    def _get_embedder(self) -> SentenceTransformer:
        """Lazy loading of embedder for compression."""
        if self._embedder is None:
            try:
                self._embedder = SentenceTransformer(
                    self.config.embedding_model_name,
                    device=self.gpu_manager.device
                )
                logger.debug("Loaded embedder for extractive compression")
            except Exception as e:
                raise CompressionError(f"Failed to load embedder for compression: {e}") from e
        return self._embedder

    def compress(self, text: str, query: str, num_sentences: int = 3) -> str:
        """
        Extractively compress text by selecting most relevant sentences.

        Args:
            text: Text to compress
            query: Query to guide sentence selection
            num_sentences: Number of sentences to select

        Returns:
            Compressed text
        """
        if not text.strip():
            return text

        if not query.strip():
            raise ValueError("Query cannot be empty for compression")

        # Split into sentences
        sentences = [s.strip() for s in self.SENTENCE_SPLIT_RE.split(text) if s.strip()]
        if not sentences:
            return text

        if len(sentences) <= num_sentences:
            return text

        try:
            # Embed sentences and query
            embedder = self._get_embedder()
            sentence_embeddings = embedder.encode(sentences, show_progress_bar=False)
            query_embedding = embedder.encode([query], show_progress_bar=False)[0]

            # Compute similarities
            similarities = cosine_similarity([query_embedding], sentence_embeddings)[0]

            # Select top sentences
            ranked_indices = np.argsort(-similarities)
            selected_indices = sorted(ranked_indices[:num_sentences])

            compressed = " ".join([sentences[i] for i in selected_indices])
            return compressed

        except Exception as e:
            logger.warning(f"Extractive compression failed, returning original text: {e}")
            return text

from openai import OpenAI

class LLMService:
    """Handles LLM-based compression and generation using OpenAI."""

    def __init__(self, config: RAGConfig):
        self.config = config
        self._client = None
        self._available = None
        self.ollama_connector = OllamaConnector(model_name=self.config.ollama_model)

    def _get_client(self) -> OpenAI:
        """Lazy initialization of OpenAI client."""
        if self._client is None:
            if not self.config.openai_api_key:
                raise ConfigurationError("OpenAI API key not configured")

            try:
                self._client = OpenAI(api_key=self.config.openai_api_key)
                self._available = True
                logger.debug("OpenAI client initialized successfully")
            except Exception as e:
                logger.error(f"Failed to initialize OpenAI client: {e}")
                self._available = False
                raise LLMServiceError(f"OpenAI client initialization failed: {e}") from e

        return self._client

    def _call_openai(self, prompt: str, max_tokens: int, temperature: float = 0.1) -> str:
        """Make a call to OpenAI API."""
        if not self._available:
            raise LLMServiceError("OpenAI service not available")

        client = self._get_client()

        try:
            response = client.chat.completions.create(
                model=self.config.llm_model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                temperature=temperature,
            )
            return response.choices[0].message.content
        except Exception as e:
            raise LLMServiceError(f"OpenAI API call failed: {e}") from e

    def compress(self, text: str, max_tokens: int, instruction: Optional[str] = None) -> str:
        """
        Compress text using LLM.

        Args:
            text: Text to compress
            max_tokens: Maximum tokens for response
            instruction: Custom instruction for compression

        Returns:
            Compressed text
        """
        if not text.strip():
            return text

        default_instruction = "Summarize and preserve entities and citations without losing information:"
        prompt = (instruction or default_instruction) + "\n\n" + text

        try:
            if self.config.model_approach == "ollama":
                result = self.ollama_connector.make_ollama_call(prompt, max_tokens=max_tokens)
                # Check if ollama returned an error
                if result.startswith("[Error:"):
                    logger.warning(f"Ollama compression failed: {result}")
                    return self._fallback_to_extractive_compression(text)
                return result
            else:
                return self._call_openai(prompt, max_tokens)
        except Exception as e:
            logger.warning(f"LLM compression failed: {e}")
            return self._fallback_to_extractive_compression(text)
    
    def _fallback_to_extractive_compression(self, text: str) -> str:
        """Fallback to simple extractive compression when LLM compression fails."""
        try:
            # Simple extractive compression: take first 3 sentences
            sentences = text.split('. ')
            if len(sentences) <= 3:
                return text
            compressed = '. '.join(sentences[:3]) + '.'
            logger.debug("Used extractive compression fallback")
            return compressed
        except Exception as e:
            logger.warning(f"Even extractive compression failed: {e}")
            return text[:500] + "..." if len(text) > 500 else text
        
class OllamaConnector:
    def __init__(self, model_name: str = None):
        # Use the model_name parameter or fall back to the global config's ollama_model
        self.model_name = model_name or config.ollama_model
        try:
            import ollama  # noqa: F401
            self.client = ollama.Client()
            logger.debug(f"Ollama client initialized for model: {self.model_name}")
        except ImportError:
            raise ImportError("Ollama library not found. Install with: pip install ollama")

    def make_ollama_call(self, system_prompt: str, temperature: float = None, max_tokens: int = None) -> str:
        start_time = time.time()

        # Use configuration defaults if not provided
        temperature = temperature if temperature is not None else 0.1
        max_tokens = max_tokens if max_tokens is not None else 512
        top_p = None  # Not configured in RAGConfig

        try:
            logger.debug(f"Making Ollama call with model: {self.model_name}")
            response = self.client.chat(
                model=self.model_name,
                messages=[{'role': 'user', 'content': system_prompt}],  # Changed from 'system' to 'user'
                options={
                    # Ollama accepts generation options via `options` dict
                    # temperature, top_p, and max token limit (num_predict)
                    # Note: some clients use `num_predict` for max tokens
                    'temperature': temperature,
                    **({'top_p': top_p} if top_p is not None else {}),
                    'num_predict': max_tokens,
                },
            )
            result = response['message']['content'].strip()
            duration = (time.time() - start_time) * 1000
            logger.debug(f"Ollama call completed in {duration:.1f}ms")
            return result
        except Exception as e:
            logger.error(f"Ollama call failed: {e}")
            # Return a simple error marker so callers can decide how to handle
            return f"[Error: {e}]"

    def test_connection(self) -> bool:
        """Return True if the configured model exists in the local Ollama instance."""
        try:
            models = self.client.list()
            return any(m.get('name') == self.model_name for m in models.get('models', []))
        except Exception:
            return False


# ---------------------------
# FiD (Fusion-in-Decoder) Service
# ---------------------------
class FiDService:
    """Handles Fusion-in-Decoder style micro-batching."""

    def __init__(self, config: RAGConfig, llm_service: LLMService):
        self.config = config
        self.llm_service = llm_service

    def batch_summarize_evidence(self, batches: List[List[ScoredChunk]], user_query: str) -> List[str]:
        """
        Generate batch-level notes from evidence chunks.

        Args:
            batches: List of chunk batches
            user_query: The original user query

        Returns:
            List of summary notes, one per batch
        """
        notes = []

        for batch in batches:
            # Format evidence items
            prompt_lines = []
            for chunk in batch:
                prompt_lines.append(f"[{chunk.id}] ({chunk.facet}) {chunk.text}")

            prompt = (
                "From the following evidence items, write a 1-3 sentence concise note summarizing the facts you will use to answer the user query. "
                "For each sentence, include the chunk id(s) in square brackets that support it.\n\n"
                f"USER QUERY: {user_query}\n\nEVIDENCE:\n" + "\n".join(prompt_lines)
            )

            try:
                note = self.llm_service.compress(
                    prompt,
                    max_tokens=160,
                    instruction="Produce 1-3 concise sentences with citations (chunk ids):"
                )
                notes.append(note)
            except Exception as e:
                logger.error(f"Failed to generate batch note: {e}")
                notes.append(f"Error processing batch: {e}")

        return notes

    def synthesize_final_answer(self, notes: List[str], user_query: str) -> str:
        """
        Synthesize final answer from batch notes.

        Args:
            notes: List of batch-level notes
            user_query: The original user query

        Returns:
            Final synthesized answer
        """
        if not notes:
            return "No evidence available to answer the query."

        prompt = (
            "Using only the notes below (which include citations to chunk ids), produce a clear, well-structured answer to the user's query. "
            "Include inline citations where appropriate in the form [chunk_id]. \n\n"
            f"USER QUERY: {user_query}\n\nNOTES:\n" + "\n".join(notes)
        )

        try:
            return self.llm_service.compress(
                prompt,
                max_tokens=512,
                instruction="Produce final answer with inline citations:"
            )
        except Exception as e:
            logger.error(f"Failed to synthesize final answer: {e}")
            return f"Error synthesizing answer: {e}"


# Global services
llm_service = LLMService(config)
fid_service = FiDService(config, llm_service)

# ---------------------------
# Utility Functions
# ---------------------------
def batchify(items: List[Any], n: int) -> List[List[Any]]:
    """Split items into batches of size n."""
    if n <= 0:
        raise ValueError("Batch size must be positive")
    return [items[i:i+n] for i in range(0, len(items), n)]


# ---------------------------
# Self-Verification Service
# ---------------------------
class SelfVerificationService:
    """Handles self-verification and targeted retrieval for answer improvement."""

    def __init__(self, config: RAGConfig, llm_service: LLMService, scoring_service: 'ScoringService',
                 extractive_compressor: ExtractiveCompressor, fid_service: FiDService):
        self.config = config
        self.llm_service = llm_service
        self.scoring_service = scoring_service
        self.extractive_compressor = extractive_compressor
        self.fid_service = fid_service

    def verify_and_maybe_hop(self, final_answer: str, selected_chunks: List[ScoredChunk],
                           all_chunks: List[Chunk], user_query: str) -> Tuple[str, bool]:
        """
        Verify answer claims and perform targeted retrieval if needed.

        Args:
            final_answer: The current final answer
            selected_chunks: Currently selected chunks
            all_chunks: All available chunks for potential retrieval
            user_query: Original user query

        Returns:
            Tuple of (updated_answer, hopped)
        """
        if not final_answer.strip():
            return final_answer, False

        # Create verification prompt
        available_chunks_text = "\n".join([f"[{chunk.id}] {chunk.text}" for chunk in selected_chunks])
        prompt = (
            "List the factual claims in the following answer. For each claim, list which chunk ids from the available evidence support it, or write 'NONE' if unsupported.\n\n"
            f"ANSWER:\n{final_answer}\n\nAVAILABLE CHUNKS:\n{available_chunks_text}"
        )

        try:
            verification = self.llm_service.compress(
                prompt,
                max_tokens=400,
                instruction="For each claim list supporting chunk ids or NONE:"
            )
        except Exception as e:
            logger.warning(f"Verification failed: {e}")
            return final_answer, False

        # Check if hop is needed
        needs_hop = "NONE" in verification.upper()
        if not needs_hop:
            return final_answer, False

        logger.info("Verification found unsupported claims, performing targeted retrieval")

        # Extract candidate terms for targeted retrieval
        candidate_terms = self._extract_candidate_terms(final_answer, selected_chunks)

        if not candidate_terms:
            logger.warning("No candidate terms found for targeted retrieval")
            return final_answer, False

        # Find best matching chunks
        query_text = " ".join(candidate_terms[:5])  # Use top 5 terms
        scored_all = self.scoring_service.score_chunks(query_text, all_chunks)

        # Select top extra chunks
        extras = []
        selected_ids = {chunk.id for chunk in selected_chunks}

        for scored_chunk in scored_all[:3]:  # Top 3
            if scored_chunk.id not in selected_ids:
                extras.append(scored_chunk)

        if not extras:
            logger.info("No additional chunks found for targeted retrieval")
            return final_answer, False

        # Add extras to selected chunks
        for extra in extras:
            selected_chunks.append(extra)

        # Re-run synthesis with additional evidence
        batches = batchify(selected_chunks, self.config.batch_size)
        notes = self.fid_service.batch_summarize_evidence(batches, user_query)
        updated_answer = self.fid_service.synthesize_final_answer(notes, user_query)

        return updated_answer, True

    def _extract_candidate_terms(self, answer: str, selected_chunks: List[ScoredChunk]) -> List[str]:
        """Extract candidate terms that appear in answer but not in selected chunks."""
        # Get all text from selected chunks
        all_selected_text = " ".join([chunk.text for chunk in selected_chunks])
        words_in_selected = set(w.lower() for w in all_selected_text.split())

        # Extract tokens from answer
        tokens = [w.lower().strip(".,()[]") for w in answer.split()]
        candidate_terms = [t for t in tokens if t not in words_in_selected and len(t) > 4]

        # Return most frequent terms
        from collections import Counter
        term_counts = Counter(candidate_terms)
        return [term for term, _ in term_counts.most_common(10)]


# Global self-verification service
# Note: This will be initialized later in the main pipeline class

# ---------------------------
# Main RAG Pipeline Orchestrator
# ---------------------------
@dataclass
class PipelineResult:
    """Result of running the RAG pipeline."""
    final_answer: str
    selected_chunks: List[Dict[str, str]]
    hopped: bool
    budgets: Dict[str, float]
    total_chunks: int
    selected_count: int


class RAGPipeline:
    """
    Main RAG pipeline orchestrator that coordinates all services.

    This class follows the single responsibility principle by delegating
    specific tasks to focused service classes.
    """

    def __init__(self, config: Optional[RAGConfig] = None, model_approach: str = "ollama"):
        """
        Initialize the RAG pipeline with all necessary services.

        Args:
            config: Optional custom configuration. If None, uses global config.
            model_approach: The model approach to use ("ollama" or "openai")
        """
        self.config = config or globals()['config']
        self.config.model_approach = model_approach
        self.gpu_manager = GPUManager(self.config)

        # Initialize all services
        self.facet_router = FacetRouter(self.config)
        self.chunk_pooler = ChunkPooler(self.config)
        self.scoring_service = ScoringService(self.config, self.gpu_manager)
        self.token_estimator = TokenEstimator(self.config)
        self.chunk_selector = ChunkSelector(self.config, self.gpu_manager, self.token_estimator)
        self.extractive_compressor = ExtractiveCompressor(self.config, self.gpu_manager)
        self.llm_service = LLMService(self.config)
        self.fid_service = FiDService(self.config, self.llm_service)
        self.self_verification_service = SelfVerificationService(
            self.config, self.llm_service, self.scoring_service,
            self.extractive_compressor, self.fid_service
        )

        logger.info("RAG Pipeline initialized successfully")

    def run(self, user_query: str, essence: List[str], systems: List[str], app: List[str]) -> Dict[str, Any]:
        """
        Run the complete RAG pipeline.

        Args:
            user_query: The user's question
            essence: List of essence facet texts
            systems: List of systems facet texts
            app: List of application facet texts

        Returns:
            Dictionary containing the final answer and metadata
        """
        try:
            logger.info(f"Starting RAG pipeline for query: {user_query[:50]}...")

            # 1. Route query to facets
            budgets = self.facet_router.route(user_query)
            logger.info("Facet budgets: %s", budgets)

            # 2. Pool chunks from all facets
            all_chunks = self.chunk_pooler.pool_chunks(essence, systems, app)
            if not all_chunks:
                return self._create_empty_result("No valid chunks provided")

            # 3. Score all chunks
            scored_chunks = self.scoring_service.score_chunks(user_query, all_chunks)
            self.gpu_manager.clear_cache()

            # 4. Sort by rerank score and take top candidates
            scored_chunks_sorted = sorted(scored_chunks, key=lambda x: x.rerank, reverse=True)
            top_candidates = scored_chunks_sorted[:self.config.rerank_topn]

            # 5. Compute token budget for evidence
            evidence_budget_tokens = int(self.config.context_tokens * self.config.evidence_target_ratio)

            # 6. Select chunks using MMR with budget constraints
            selected_chunks = self.chunk_selector.select_chunks(top_candidates, evidence_budget_tokens)
            if not selected_chunks:
                return self._create_empty_result("No chunks selected within token budget")

            logger.info(f"Selected {len(selected_chunks)} chunks for final processing")

            # 7. FiD micro-batching and synthesis (using original text)
            batches = batchify(selected_chunks, self.config.batch_size)
            notes = self.fid_service.batch_summarize_evidence(batches, user_query)
            final_answer = self.fid_service.synthesize_final_answer(notes, user_query)

            # 10. Self-verification and potential targeted retrieval
            final_answer_updated, hopped = self.self_verification_service.verify_and_maybe_hop(
                final_answer, selected_chunks, all_chunks, user_query
            )

            # Create result
            result = PipelineResult(
                final_answer=final_answer_updated,
                selected_chunks=[
                    {
                        "id": chunk.id,
                        "facet": chunk.facet,
                        "text": chunk.text,
                        "scores": {
                            "embedding_similarity": round(chunk.emb_sim, 4),
                            "bm25_score": round(chunk.bm25, 4),
                            "rrf_score": round(chunk.rrf, 4),
                            "rerank_score": round(chunk.rerank, 4),
                            "final_value": round(chunk.value, 4)
                        }
                    } for chunk in selected_chunks
                ],
                hopped=hopped,
                budgets=budgets,
                total_chunks=len(all_chunks),
                selected_count=len(selected_chunks)
            )

            logger.info(f"Pipeline completed successfully. Hopped: {hopped}")
            return self._result_to_dict(result)

        except Exception as e:
            logger.error(f"Pipeline execution failed: {e}", exc_info=True)
            return self._create_error_result(str(e))

    def _create_empty_result(self, message: str) -> Dict[str, Any]:
        """Create a result for empty/invalid inputs."""
        return {
            "final_answer": f"No results: {message}",
            "selected_chunks": [],
            "hopped": False,
            "budgets": {},
            "total_chunks": 0,
            "selected_count": 0
        }

    def _create_error_result(self, error_message: str) -> Dict[str, Any]:
        """Create a result for error cases."""
        return {
            "final_answer": f"Error: {error_message}",
            "selected_chunks": [],
            "hopped": False,
            "budgets": {},
            "total_chunks": 0,
            "selected_count": 0
        }

    def _result_to_dict(self, result: PipelineResult) -> Dict[str, Any]:
        """Convert PipelineResult to dictionary."""
        return {
            "final_answer": result.final_answer,
            "selected_chunks": result.selected_chunks,
            "hopped": result.hopped,
            "budgets": result.budgets,
            "total_chunks": result.total_chunks,
            "selected_count": result.selected_count
        }

# ---------------------------
# CLI Demo and Utilities
# ---------------------------
def load_data_from_json(json_path: str) -> Tuple[List[str], List[str], List[str]]:
    """
    Load facet data from JSON file.

    Args:
        json_path: Path to JSON file containing facet data

    Returns:
        Tuple of (essence, systems, application) lists
    """
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        essence = data.get("essence", [])
        systems = data.get("systems", [])
        application = data.get("app", [])  # Note: using "app" as key to match original

        logger.info(f"Loaded data: {len(essence)} essence, {len(systems)} systems, {len(application)} application chunks")
        return essence, systems, application

    except FileNotFoundError:
        raise FileNotFoundError(f"Data file not found: {json_path}")
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON in data file: {e}")
    except KeyError as e:
        raise ValueError(f"Missing required key in data file: {e}")


def run_cli_demo():
    """Run the CLI demonstration of the RAG pipeline."""
    import argparse

    parser = argparse.ArgumentParser(description="Run Hyde RAG Pipeline")
    parser.add_argument(
        "--query",
        type=str,
        default="How has context engineering enhanced my capability when building RAG pipelines?",
        help="User query for the RAG pipeline"
    )
    parser.add_argument(
        "--data-file",
        type=str,
        default="hyde_response.json",
        help="Path to JSON file containing facet data"
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose logging"
    )

    args = parser.parse_args()

    # Configure logging
    if args.verbose:
        logger.remove()  # Remove default handler
        logger.add(
            lambda msg: print(msg, end=""),
            level="DEBUG",
            format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>"
        )

    try:
        # Load data
        logger.info(f"Loading data from {args.data_file}")
        essence, systems, app = load_data_from_json(args.data_file)
        
        # lets give options to choose if he/she wants to use ollama or openai, if ollama is chosen, then we will use the ollama model, if openai is chosen, then we will use the openai model
        model_choice = int(input("Do you want to use ollama or openai? (ollama- 1/openai- 2): "))
        if model_choice == 1:
            model_approach = "ollama"
            config.ollama_model = "llama3.1:8b-instruct-q4_K_M"
        elif model_choice == 2:
            model_approach = "openai"
            config.ollama_model = "gpt-4o-mini"
        else:
            logger.error("Invalid choice. Please enter '1' or '2'.")
            print("Invalid choice. Please enter '1' or '2'.")
            return 1

        # Initialize and run pipeline
        logger.info("Initializing RAG pipeline")
        pipeline = RAGPipeline(model_approach = model_approach)

        logger.info(f"Running pipeline with query: {args.query}")
        result = pipeline.run(args.query, essence, systems, app)

        # Display results
        print('\n' + '='*50)
        print('FINAL ANSWER')
        print('='*50)
        print(result['final_answer'])

        print('\n' + '='*50)
        print('PIPELINE METADATA')
        print('='*50)
        print(f"Total chunks processed: {result['total_chunks']}")
        print(f"Chunks selected: {result['selected_count']}")
        print(f"Self-verification hop performed: {result['hopped']}")
        print(f"Facet budgets: {result['budgets']}")

        print('\n' + '='*50)
        print('ALL SELECTED CHUNKS WITH SCORES')
        print('='*50)
        for idx, chunk in enumerate(result['selected_chunks'], 1):
            print(f"\n{idx}. {chunk['id']} ({chunk['facet']})")
            print("-" * 60)
            print("SCORES:")
            scores = chunk.get('scores', {})
            print(f"  • Embedding Similarity: {scores.get('embedding_similarity', 'N/A')}")
            print(f"  • BM25 Score:          {scores.get('bm25_score', 'N/A')}")
            print(f"  • RRF Score:           {scores.get('rrf_score', 'N/A')}")
            print(f"  • Rerank Score:        {scores.get('rerank_score', 'N/A')}")
            print(f"  • Final Value:         {scores.get('final_value', 'N/A')}")
            print("\nCONTENT:")
            print(chunk.get('text', '[No text available]'))

    except Exception as e:
        logger.error(f"Demo failed: {e}", exc_info=True)
        print(f"\nError: {e}")
        return 1

    return 0


if __name__ == "__main__":
    exit(run_cli_demo())