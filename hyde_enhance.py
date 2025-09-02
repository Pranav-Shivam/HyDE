"""
Enhanced Budgeted RAG Pipeline with FastAPI - Complete Implementation
Resolves all missing features from original hyde.py with full FastAPI integration.
"""

import os
import math
import re
import time
import asyncio
from dataclasses import dataclass
from typing import List, Dict, Any, Optional, Tuple, Union
from pathlib import Path
import json
from collections import Counter
import string

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer, CrossEncoder
import torch
from rank_bm25 import BM25Okapi
from loguru import logger
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from contextlib import asynccontextmanager
import uvicorn

# Optional tiktoken for accurate token estimation
try:
    import tiktoken
    TIKTOKEN_AVAILABLE = True
except ImportError:
    tiktoken = None
    TIKTOKEN_AVAILABLE = False

load_dotenv()

# ---------------------------
# Custom Exceptions
# ---------------------------
class RAGPipelineError(Exception):
    pass

class ConfigurationError(RAGPipelineError):
    pass

class ScoringError(RAGPipelineError):
    pass

class CompressionError(RAGPipelineError):
    pass

class LLMServiceError(RAGPipelineError):
    pass

# ---------------------------
# Configuration
# ---------------------------
@dataclass
class RAGConfig:
    # Model configuration
    embedding_model_name: str = os.getenv("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2")
    reranker_model_name: str = os.getenv("RERANKER_MODEL_NAME", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    llm_model: str = os.getenv("RAG_LLM_MODEL", "gpt-4o-mini")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "llama3.1:8b-instruct-q4_K_M")
    model_approach: str = os.getenv("MODEL_APPROACH", "ollama")
    openai_api_key: Optional[str] = os.getenv("OPENAI_API_KEY")

    # Pipeline hyperparameters
    candidate_pool: int = int(os.getenv("CANDIDATE_POOL", "50"))
    rerank_topn: int = int(os.getenv("RERANK_TOPN", "20"))
    evidence_target_ratio: float = float(os.getenv("EVIDENCE_TARGET_RATIO", "0.45"))
    context_tokens: int = int(os.getenv("CONTEXT_TOKENS", "8192"))
    max_compressed_per_item: int = int(os.getenv("MAX_COMPRESSED_PER_ITEM", "120"))
    batch_size: int = int(os.getenv("BATCH_SIZE", "4"))
    mmr_lambda: float = float(os.getenv("MMR_LAMBDA", "0.6"))
    rrf_k: int = int(os.getenv("RRF_K", "60"))

    # Value weights for selection
    relevance_weight: float = float(os.getenv("RELEVANCE_WEIGHT", "0.5"))
    novelty_weight: float = float(os.getenv("NOVELTY_WEIGHT", "0.3"))
    authority_weight: float = float(os.getenv("AUTHORITY_WEIGHT", "0.2"))

    # GPU configuration
    gpu_memory_fraction: float = float(os.getenv("GPU_MEMORY_FRACTION", "0.8"))
    enable_cudnn_benchmark: bool = os.getenv("ENABLE_CUDNN_BENCHMARK", "true").lower() == "true"

    # Timeouts and retries
    llm_timeout: int = int(os.getenv("LLM_TIMEOUT", "30"))
    max_retries: int = int(os.getenv("MAX_RETRIES", "3"))
    retry_delay: float = float(os.getenv("RETRY_DELAY", "1.0"))

    # Compression flags (disabled by default for clean PDF chunks)
    enable_extractive_compression: bool = os.getenv("ENABLE_EXTRACTIVE_COMPRESSION", "false").lower() == "true"
    enable_llm_compression: bool = os.getenv("ENABLE_LLM_COMPRESSION", "false").lower() == "true"

    # Performance optimization flags
    llm_concurrency: int = int(os.getenv("LLM_CONCURRENCY", "3"))
    enable_verification: bool = os.getenv("ENABLE_VERIFICATION", "true").lower() == "true"
    enable_model_warmup: bool = os.getenv("ENABLE_MODEL_WARMUP", "true").lower() == "true"

    # Optimized FiD parameters for speed
    fid_batch_note_tokens: int = int(os.getenv("FID_BATCH_NOTE_TOKENS", "120"))
    fid_final_answer_tokens: int = int(os.getenv("FID_FINAL_ANSWER_TOKENS", "400"))
    fid_batch_threshold: float = float(os.getenv("FID_BATCH_THRESHOLD", "0.4"))

    def __post_init__(self):
        if self.model_approach == "openai" and not self.openai_api_key:
            raise ConfigurationError("OPENAI_API_KEY required when using OpenAI")
        
        if not (0 <= self.evidence_target_ratio <= 1):
            raise ConfigurationError("EVIDENCE_TARGET_RATIO must be between 0 and 1")
        
        if not (0 <= self.mmr_lambda <= 1):
            raise ConfigurationError("MMR_LAMBDA must be between 0 and 1")
        
        # Normalize weights instead of raising error
        weight_sum = self.relevance_weight + self.novelty_weight + self.authority_weight
        if weight_sum > 0:
            self.relevance_weight /= weight_sum
            self.novelty_weight /= weight_sum
            self.authority_weight /= weight_sum

    @property
    def value_weights(self) -> Dict[str, float]:
        return {
            "relevance": self.relevance_weight,
            "novelty": self.novelty_weight,
            "authority": self.authority_weight
        }

# ---------------------------
# GPU Configuration
# ---------------------------
class GPUManager:
    def __init__(self, config: RAGConfig):
        self.config = config
        self.device = self._get_device()

    def _get_device(self) -> torch.device:
        if torch.cuda.is_available():
            device = torch.device("cuda")
            logger.info(f"Using GPU: {torch.cuda.get_device_name(0)}")
            torch.cuda.set_per_process_memory_fraction(self.config.gpu_memory_fraction)
            if self.config.enable_cudnn_benchmark:
                torch.backends.cudnn.benchmark = True
            return device
        else:
            device = torch.device("cpu")
            logger.info("Using CPU for computation")
            return device

    def clear_cache(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

# ---------------------------
# Utils
# ---------------------------
class TokenEstimator:
    def __init__(self, config: RAGConfig):
        self.config = config
        self._encoder = None
        self._setup_encoder()

    def _setup_encoder(self) -> None:
        if TIKTOKEN_AVAILABLE:
            try:
                self._encoder = tiktoken.encoding_for_model(self.config.llm_model)
                logger.info(f"Token encoder initialized for model: {self.config.llm_model}")
            except Exception as e:
                self._encoder = tiktoken.get_encoding("cl100k_base")
                logger.info(f"Using fallback encoder (cl100k_base) due to: {e}")
        else:
            logger.warning("tiktoken not available, using character-based estimation")

    def estimate(self, text: str) -> int:
        if self._encoder:
            try:
                tokens = len(self._encoder.encode(text))
                # Add 20% safety margin for Llama models
                if "llama" in self.config.llm_model.lower() or "llama" in self.config.ollama_model.lower():
                    tokens = int(tokens * 1.2)
                return tokens
            except Exception:
                pass
        return max(1, int(len(text) / 4))

def normalize_text(text: str) -> str:
    if not isinstance(text, str):
        raise ValueError("Input must be a string")
    return " ".join(text.split())

def tokenize_for_bm25(text: str) -> List[str]:
    # Improved BM25 tokenization with lowercasing and punctuation removal
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    return text.split()

# ---------------------------
# Facet Router
# ---------------------------
class FacetRouter:
    ESSENCE_KEYWORDS = ["why", "essence", "principle", "concept", "explain", "theory", "foundation"]
    APPLICATION_KEYWORDS = ["how", "implement", "deploy", "build", "steps", "example", "usage", "practice"]
    SYSTEMS_KEYWORDS = ["architecture", "interaction", "system", "dependency", "design", "structure", "framework"]

    def __init__(self, config: RAGConfig):
        self.config = config

    def route(self, query: str) -> Dict[str, float]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string")

        q = query.lower().strip()
        budgets = {"essence": 1.0, "systems": 1.0, "application": 1.0}

        route_type = "balanced"
        if self._matches_keywords(q, self.ESSENCE_KEYWORDS):
            budgets = {"essence": 1.6, "systems": 1.0, "application": 0.8}
            route_type = "essence-focused"
        elif self._matches_keywords(q, self.APPLICATION_KEYWORDS):
            budgets = {"essence": 0.8, "systems": 1.0, "application": 1.6}
            route_type = "application-focused"
        elif self._matches_keywords(q, self.SYSTEMS_KEYWORDS):
            budgets = {"essence": 0.8, "systems": 1.6, "application": 1.0}
            route_type = "systems-focused"

        total = sum(budgets.values())
        normalized_budgets = {k: v / total for k, v in budgets.items()}
        logger.info(f"Query routed as {route_type} - budgets: {normalized_budgets}")
        return normalized_budgets

    def _matches_keywords(self, query: str, keywords: List[str]) -> bool:
        return any(keyword in query for keyword in keywords)

# ---------------------------
# Data Models
# ---------------------------
@dataclass
class Chunk:
    facet: str
    id: str
    text: str
    source_score: float = 1.0
    compressed: Optional[str] = None

    def __post_init__(self):
        if not self.facet or not self.id or not self.text:
            raise ValueError("Chunk must have facet, id, and text")

@dataclass
class ScoredChunk:
    chunk: Chunk
    emb_sim: float = 0.0
    bm25: float = 0.0
    rrf: float = 0.0
    rerank: float = 0.0
    value: float = 0.0
    embedding: Optional[np.ndarray] = None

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
# Shared Embedder Service
# ---------------------------
class SharedEmbedderService:
    def __init__(self, config: RAGConfig, gpu_manager: GPUManager):
        self.config = config
        self.gpu_manager = gpu_manager
        self._embedder = None
        self._embedding_cache = {}

    def _get_embedder(self) -> SentenceTransformer:
        if self._embedder is None:
            logger.info(f"Loading embedding model: {self.config.embedding_model_name}")
            start_time = time.time()
            self._embedder = SentenceTransformer(
                self.config.embedding_model_name,
                device=self.gpu_manager.device
            )
            load_time = time.time() - start_time
            logger.info(f"Embedding model loaded successfully in {load_time:.2f}s")
        return self._embedder

    def embed_texts(self, texts: List[str], cache_key: Optional[str] = None) -> np.ndarray:
        if cache_key and cache_key in self._embedding_cache:
            return self._embedding_cache[cache_key]
        
        embedder = self._get_embedder()
        batch_size = 32 if self.gpu_manager.device.type == "cuda" else 16
        
        embeddings = embedder.encode(
            texts,
            show_progress_bar=False,
            batch_size=batch_size
        )
        embeddings = np.asarray(embeddings)
        
        if cache_key:
            self._embedding_cache[cache_key] = embeddings
            
        return embeddings

# ---------------------------
# Pooling / Preprocessing
# ---------------------------
class ChunkPooler:
    def __init__(self, config: RAGConfig):
        self.config = config

    def pool_chunks(self, essence: List[str], systems: List[str], application: List[str]) -> List[Chunk]:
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
                    continue

                chunk = Chunk(
                    facet=facet_name,
                    id=f"{facet_name}_{idx}",
                    text=text,
                    source_score=1.0
                )
                all_chunks.append(chunk)

        logger.info(f"Created pool of {len(all_chunks)} chunks")
        return all_chunks

# ---------------------------
# BM25 Service
# ---------------------------
class BM25Service:
    def __init__(self, config: RAGConfig):
        self.config = config

    def build_index(self, chunks: List[Chunk]) -> BM25Okapi:
        if not chunks:
            raise ValueError("Cannot build BM25 index from empty chunk list")

        logger.info(f"Building BM25 index for {len(chunks)} chunks")
        start_time = time.time()
        tokenized = [tokenize_for_bm25(chunk.text) for chunk in chunks]
        bm25_index = BM25Okapi(tokenized)
        build_time = time.time() - start_time
        logger.info(f"BM25 index built successfully in {build_time:.2f}s with {len(tokenized)} documents")
        return bm25_index

    def score(self, bm25: BM25Okapi, query: str, chunks: List[Chunk]) -> List[float]:
        if not query.strip():
            raise ValueError("Query cannot be empty")
        
        query_terms = tokenize_for_bm25(query)
        scores = bm25.get_scores(query_terms)
        return scores.tolist()

# ---------------------------
# Cross-Encoder Service
# ---------------------------
class CrossEncoderService:
    def __init__(self, config: RAGConfig, gpu_manager: GPUManager):
        self.config = config
        self.gpu_manager = gpu_manager
        self._reranker = None

    def _get_reranker(self) -> CrossEncoder:
        if self._reranker is None:
            logger.info(f"Loading cross-encoder: {self.config.reranker_model_name}")
            start_time = time.time()
            self._reranker = CrossEncoder(
                self.config.reranker_model_name,
                device=self.gpu_manager.device
            )
            load_time = time.time() - start_time
            logger.info(f"Cross-encoder model loaded successfully in {load_time:.2f}s")
        return self._reranker

    def rerank(self, query: str, texts: List[str]) -> np.ndarray:
        if not query.strip() or not texts:
            raise ValueError("Query and texts cannot be empty")

        reranker = self._get_reranker()
        pairs = [(query, text) for text in texts]
        scores = reranker.predict(pairs)
        return np.array(scores)

# ---------------------------
# Score Fusion Service
# ---------------------------
class ScoreFusionService:
    def __init__(self, config: RAGConfig):
        self.config = config

    def fuse_scores(self, emb_scores: np.ndarray, bm25_scores: np.ndarray) -> np.ndarray:
        # Improved RRF with k parameter for stability
        emb_ranks = np.argsort(np.argsort(-emb_scores))
        bm25_ranks = np.argsort(np.argsort(-np.array(bm25_scores)))

        rrf_scores = (np.array([1.0 / (self.config.rrf_k + r) for r in emb_ranks]) +
                     np.array([1.0 / (self.config.rrf_k + r) for r in bm25_ranks]))
        return rrf_scores

# ---------------------------
# Main Scoring Service
# ---------------------------
class ScoringService:
    def __init__(self, config: RAGConfig, gpu_manager: GPUManager, shared_embedder: SharedEmbedderService):
        self.config = config
        self.gpu_manager = gpu_manager
        self.shared_embedder = shared_embedder
        self.cross_encoder_service = CrossEncoderService(config, gpu_manager)
        self.score_fusion_service = ScoreFusionService(config)
        self.bm25_service = BM25Service(config)

    def score_chunks(self, query: str, chunks: List[Chunk]) -> List[ScoredChunk]:
        if not query.strip() or not chunks:
            logger.warning("Empty query or no chunks provided to score_chunks")
            return []

        logger.info(f"Scoring {len(chunks)} chunks")
        texts = [chunk.text for chunk in chunks]

        # Get embeddings
        query_embedding = self.shared_embedder.embed_texts([query])[0]
        chunk_embeddings = self.shared_embedder.embed_texts(texts)
        emb_similarities = cosine_similarity([query_embedding], chunk_embeddings)[0]

        # BM25 scoring
        bm25_index = self.bm25_service.build_index(chunks)
        bm25_scores = self.bm25_service.score(bm25_index, query, chunks)

        # RRF fusion
        rrf_scores = self.score_fusion_service.fuse_scores(emb_similarities, bm25_scores)

        # Create scored chunks with embeddings for reuse
        scored_chunks = []
        for i, chunk in enumerate(chunks):
            scored_chunk = ScoredChunk(
                chunk=chunk,
                emb_sim=float(emb_similarities[i]),
                bm25=float(bm25_scores[i]),
                rrf=float(rrf_scores[i]),
                embedding=chunk_embeddings[i]
            )
            scored_chunks.append(scored_chunk)

        # Pre-filter using RRF before cross-encoder
        scored_chunks_sorted = sorted(scored_chunks, key=lambda x: x.rrf, reverse=True)
        top_candidates = scored_chunks_sorted[:self.config.candidate_pool]

        # Cross-encoder reranking on filtered candidates
        if top_candidates:
            candidate_texts = [sc.text for sc in top_candidates]
            rerank_scores = self.cross_encoder_service.rerank(query, candidate_texts)
            
            for i, scored_chunk in enumerate(top_candidates):
                scored_chunk.rerank = float(rerank_scores[i])

        # Add remaining chunks with zero rerank scores
        remaining_chunks = scored_chunks_sorted[self.config.candidate_pool:]
        for chunk in remaining_chunks:
            chunk.rerank = 0.0

        all_scored = top_candidates + remaining_chunks
        logger.info(f"Completed scoring with pre-filtering")
        return all_scored

# ---------------------------
# Score Normalizer
# ---------------------------
class ScoreNormalizer:
    @staticmethod
    def normalize_scores(scored_chunks: List[ScoredChunk], key: str) -> None:
        if not scored_chunks:
            logger.debug(f"No chunks to normalize for key: {key}")
            return

        values = np.array([getattr(chunk, key, 0.0) for chunk in scored_chunks])

        if values.max() == values.min():
            logger.debug(f"All {key} values are identical ({values.max():.4f}), setting normalized scores to 0.0")
            for chunk in scored_chunks:
                setattr(chunk, f"{key}_norm", 0.0)
            return

        mn, mx = values.min(), values.max()
        logger.debug(f"Normalizing {key} scores - range: [{mn:.4f}, {mx:.4f}]")
        for chunk, v in zip(scored_chunks, values):
            normalized_value = float((v - mn) / (mx - mn))
            setattr(chunk, f"{key}_norm", normalized_value)
        logger.debug(f"Completed normalization of {key} scores")

# ---------------------------
# Chunk Selector with Facet Budgets
# ---------------------------
class ChunkSelector:
    def __init__(self, config: RAGConfig, token_estimator: TokenEstimator):
        self.config = config
        self.token_estimator = token_estimator
        self.score_normalizer = ScoreNormalizer()

    def select_chunks(self, scored_chunks: List[ScoredChunk], token_budget: int,
                     facet_budgets: Dict[str, float]) -> List[ScoredChunk]:
        if not scored_chunks or token_budget <= 0:
            logger.warning(f"Invalid selection parameters - chunks: {len(scored_chunks) if scored_chunks else 0}, budget: {token_budget}")
            return []

        logger.info(f"Selecting chunks with token budget {token_budget} from {len(scored_chunks)} candidates")

        # Normalize scores
        self.score_normalizer.normalize_scores(scored_chunks, "rerank")
        self.score_normalizer.normalize_scores(scored_chunks, "rrf")
        self.score_normalizer.normalize_scores(scored_chunks, "emb_sim")

        # Compute value scores with facet budgets and novelty weight
        for chunk in scored_chunks:
            relevance = getattr(chunk, 'rerank_norm', 0.0)
            rrf_contrib = getattr(chunk, 'rrf_norm', 0.0)
            authority = chunk.chunk.source_score
            facet_boost = facet_budgets.get(chunk.facet, 1.0)
            
            chunk.value = (
                self.config.relevance_weight * relevance +
                self.config.novelty_weight * rrf_contrib +
                self.config.authority_weight * authority
            ) * facet_boost

        # MMR-style selection with diversity
        selected = []
        selected_embs = []
        remaining = sorted(scored_chunks, key=lambda x: x.value, reverse=True)
        used_tokens = 0

        while remaining and used_tokens < token_budget:
            best_idx = None
            best_score = -1e9

            for idx, cand in enumerate(remaining):
                est_cost = self.token_estimator.estimate(cand.text)
                
                # Calculate novelty penalty
                if not selected_embs:
                    novelty = 1.0
                else:
                    if cand.embedding is not None:
                        sims = cosine_similarity([cand.embedding], np.vstack(selected_embs))[0]
                        max_sim = float(np.max(sims))
                        novelty = 1.0 - max_sim
                    else:
                        novelty = 0.5  # Default novelty if no embedding

                # MMR score
                value = getattr(cand, 'value', 0.0)
                mmr_score = (value * self.config.mmr_lambda +
                           (1 - self.config.mmr_lambda) * novelty) / max(1, est_cost)

                if mmr_score > best_score:
                    best_score = mmr_score
                    best_idx = idx

            if best_idx is None:
                break

            pick = remaining.pop(best_idx)
            pick_cost = self.token_estimator.estimate(pick.text)

            if used_tokens + pick_cost > token_budget and selected:
                break

            selected.append(pick)
            if pick.embedding is not None:
                selected_embs.append(pick.embedding)
            used_tokens += pick_cost

        logger.info(f"Selected {len(selected)} chunks using {used_tokens} tokens")
        return selected

# ---------------------------
# Compression Services
# ---------------------------
class ExtractiveCompressor:
    SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

    def __init__(self, config: RAGConfig, shared_embedder: SharedEmbedderService):
        self.config = config
        self.shared_embedder = shared_embedder

    def compress(self, text: str, query: str, num_sentences: int = 3) -> str:
        if not text.strip() or not query.strip():
            return text

        sentences = [s.strip() for s in self.SENTENCE_SPLIT_RE.split(text) if s.strip()]
        if len(sentences) <= num_sentences:
            logger.debug(f"Text has {len(sentences)} sentences, no compression needed")
            return text

        try:
            logger.debug(f"Compressing text with {len(sentences)} sentences to {num_sentences} sentences")
            sentence_embeddings = self.shared_embedder.embed_texts(sentences)
            query_embedding = self.shared_embedder.embed_texts([query])[0]
            similarities = cosine_similarity([query_embedding], sentence_embeddings)[0]

            ranked_indices = np.argsort(-similarities)
            selected_indices = sorted(ranked_indices[:num_sentences])
            compressed = " ".join([sentences[i] for i in selected_indices])
            compression_ratio = len(compressed) / len(text)
            logger.debug(f"Extractive compression completed - ratio: {compression_ratio:.2f}")
            return compressed
        except Exception as e:
            logger.warning(f"Extractive compression failed: {e}")
            return text

# ---------------------------
# LLM Services
# ---------------------------
class OllamaConnector:
    def __init__(self, model_name: str, config: RAGConfig):
        self.model_name = model_name
        self.config = config
        try:
            import ollama
            self.client = ollama.Client()
        except ImportError:
            raise ImportError("Ollama library not found. Install with: pip install ollama")

    async def make_ollama_call(self, prompt: str, max_tokens: int = 512) -> str:
        start_time = time.time()
        try:
            logger.info(f"Making Ollama call with model: {self.model_name}")
            response = await asyncio.wait_for(
                asyncio.to_thread(
                    self.client.chat,
                    model=self.model_name,
                    messages=[{'role': 'user', 'content': prompt}],
                    options={
                        'temperature': 0.1,
                        'num_predict': max_tokens,
                    }
                ),
                timeout=self.config.llm_timeout
            )
            logger.info(f"Ollama call completed in {time.time() - start_time:.2f}s")
            return response['message']['content'].strip()
        except asyncio.TimeoutError:
            raise LLMServiceError("Ollama call timed out")
        except Exception as e:
            raise LLMServiceError(f"Ollama call failed: {e}")

class LLMService:
    def __init__(self, config: RAGConfig):
        self.config = config
        self._client = None
        self.ollama_connector = None
        if config.model_approach == "ollama":
            self.ollama_connector = OllamaConnector(config.ollama_model, config)

    def _get_openai_client(self):
        if self._client is None:
            try:
                from openai import OpenAI
                self._client = OpenAI(api_key=self.config.openai_api_key)
            except ImportError:
                raise LLMServiceError("OpenAI library not found. Install with: pip install openai")
        return self._client

    async def compress(self, text: str, max_tokens: int, instruction: Optional[str] = None) -> str:
        if not text.strip():
            return text

        default_instruction = "Summarize and preserve entities and citations without losing information:"
        prompt = (instruction or default_instruction) + "\n\n" + text

        start_time = time.time()
        for attempt in range(self.config.max_retries):
            try:
                if self.config.model_approach == "ollama":
                    result = await self.ollama_connector.make_ollama_call(prompt, max_tokens)
                    logger.info(f"Ollama compression completed in {time.time() - start_time:.2f}s")
                    return result
                else:
                    result = await self._call_openai(prompt, max_tokens)
                    logger.info(f"Total tokens: {result.usage.total_tokens}, and time taken: {time.time() - start_time}")
                    return result
            except Exception as e:
                if attempt == self.config.max_retries - 1:
                    logger.warning(f"LLM compression failed after {self.config.max_retries} attempts: {e}")
                    return self._fallback_compression(text)
                await asyncio.sleep(self.config.retry_delay * (2 ** attempt))

    async def _call_openai(self, prompt: str, max_tokens: int) -> str:
        client = self._get_openai_client()
        try:
            start_time = time.time()
            logger.info(f"Making OpenAI call with model: {self.config.llm_model}")
            response = await asyncio.wait_for(
                asyncio.to_thread(
                    client.chat.completions.create,
                    model=self.config.llm_model,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=max_tokens,
                    temperature=0.1,
                ),
                timeout=self.config.llm_timeout
            )
            logger.info(f"Total tokens: {response.usage.total_tokens}, and time taken: {time.time() - start_time}")
            return response.choices[0].message.content
        except asyncio.TimeoutError:
            raise LLMServiceError("OpenAI call timed out")
        except Exception as e:
            raise LLMServiceError(f"OpenAI call failed: {e}")

    def _fallback_compression(self, text: str) -> str:
        sentences = text.split('. ')
        if len(sentences) <= 3:
            return text
        return '. '.join(sentences[:3]) + '.'

# ---------------------------
# FiD Service with Dynamic Batching
# ---------------------------
class FiDService:
    def __init__(self, config: RAGConfig, llm_service: LLMService, token_estimator: TokenEstimator):
        self.config = config
        self.llm_service = llm_service
        self.token_estimator = token_estimator

    def create_evidence_digest(self, chunks: List[ScoredChunk]) -> str:
        # Create concise evidence digest with citations
        digest_lines = []
        for chunk in chunks[:5]:  # Top 5 for digest
            facet_tag = f"({chunk.facet})"
            preview = chunk.text[:100] + "..." if len(chunk.text) > 100 else chunk.text
            digest_lines.append(f"• [{chunk.id}] {facet_tag} {preview}")
        
        return "EVIDENCE DIGEST:\n" + "\n".join(digest_lines) + "\n"

    def create_bookend_snippet(self) -> str:
        return "\nRemember to cite sources using [chunk_id] format for all claims."

    def dynamic_batchify(self, chunks: List[ScoredChunk], base_prompt_tokens: int) -> List[List[ScoredChunk]]:
        # Dynamic batching based on token estimates
        logger.info(f"Dynamic batching {len(chunks)} chunks with base tokens: {base_prompt_tokens}")
        batches = []
        current_batch = []
        current_tokens = base_prompt_tokens
        max_batch_tokens = self.config.context_tokens * self.config.fid_batch_threshold

        for chunk in chunks:
            chunk_text = chunk.chunk.compressed or chunk.text
            chunk_tokens = self.token_estimator.estimate(f"[{chunk.id}] ({chunk.facet}) {chunk_text}")

            # Check if adding this chunk would exceed reasonable batch size
            if current_tokens + chunk_tokens > max_batch_tokens and current_batch:
                logger.debug(f"Creating batch with {len(current_batch)} chunks, {current_tokens} tokens")
                batches.append(current_batch)
                current_batch = [chunk]
                current_tokens = base_prompt_tokens + chunk_tokens
            else:
                current_batch.append(chunk)
                current_tokens += chunk_tokens

        if current_batch:
            logger.debug(f"Final batch with {len(current_batch)} chunks, {current_tokens} tokens")
            batches.append(current_batch)

        logger.info(f"Created {len(batches)} batches from {len(chunks)} chunks")
        return batches

    async def batch_summarize_evidence(self, batches: List[List[ScoredChunk]], user_query: str) -> List[str]:
        logger.info(f"Processing {len(batches)} batches for evidence summarization (parallel={self.config.llm_concurrency})")
        base_prompt = f"USER QUERY: {user_query}\n\nEVIDENCE:\n"
        semaphore = asyncio.Semaphore(self.config.llm_concurrency)

        async def summarize_one_batch(batch_idx: int, batch: List[ScoredChunk]) -> str:
            logger.debug(f"Processing batch {batch_idx+1}/{len(batches)} with {len(batch)} chunks")
            prompt_lines = []
            for chunk in batch:
                chunk_text = chunk.chunk.compressed or chunk.text
                prompt_lines.append(f"[{chunk.id}] ({chunk.facet}) {chunk_text}")

            prompt = (
                "From the following evidence items, write 1-3 concise sentences summarizing facts to answer the user query. "
                "Include chunk id(s) in square brackets for each sentence.\n\n"
                f"{base_prompt}" + "\n".join(prompt_lines)
            )

            async with semaphore:
                start_time = time.time()
                try:
                    note = await self.llm_service.compress(
                        prompt,
                        max_tokens=self.config.fid_batch_note_tokens,
                        instruction="Produce 1-3 concise sentences with citations:"
                    )
                    batch_time = time.time() - start_time
                    logger.debug(f"Batch {batch_idx+1} summarized in {batch_time:.2f}s")
                    return note
                except Exception as e:
                    logger.error(f"Failed to generate batch note {batch_idx+1}: {e}")
                    return f"Error processing batch: {e}"

        # Run all batches in parallel with semaphore limiting concurrency
        tasks = [summarize_one_batch(i, batch) for i, batch in enumerate(batches)]
        notes = await asyncio.gather(*tasks)
        
        logger.info(f"Completed processing {len(batches)} batches, generated {len(notes)} notes")
        return list(notes)

    async def synthesize_final_answer(self, notes: List[str], user_query: str, 
                                    evidence_digest: str, bookend: str) -> str:
        if not notes:
            return "No evidence available to answer the query."

        prompt = (
            f"{evidence_digest}\n"
            "Using the notes below (which include citations), produce a clear, well-structured answer. "
            "Include inline citations [chunk_id] for all claims.\n\n"
            f"USER QUERY: {user_query}\n\nNOTES:\n" + "\n".join(notes) + f"\n{bookend}"
        )

        try:
            return await self.llm_service.compress(
                prompt,
                max_tokens=self.config.fid_final_answer_tokens,
                instruction="Produce final answer with inline citations:"
            )
        except Exception as e:
            logger.error(f"Failed to synthesize final answer: {e}")
            return f"Error synthesizing answer: {e}"

# ---------------------------
# Self-Verification Service
# ---------------------------
class SelfVerificationService:
    def __init__(self, config: RAGConfig, llm_service: LLMService, scoring_service: ScoringService,
                 fid_service: FiDService):
        self.config = config
        self.llm_service = llm_service
        self.scoring_service = scoring_service
        self.fid_service = fid_service

    async def verify_and_maybe_hop(self, final_answer: str, selected_chunks: List[ScoredChunk],
                                 all_chunks: List[Chunk], user_query: str) -> Tuple[str, bool]:
        logger.info(f"Starting self-verification with {len(selected_chunks)} selected chunks")
        if not final_answer.strip():
            logger.warning("Empty final answer provided to verification")
            return final_answer, False

        available_chunks_text = "\n".join([f"[{chunk.id}] {chunk.text}" for chunk in selected_chunks])
        prompt = (
            "List factual claims in the answer. For each claim, list supporting chunk ids or write 'NONE'.\n\n"
            f"ANSWER:\n{final_answer}\n\nAVAILABLE CHUNKS:\n{available_chunks_text}"
        )

        try:
            verification = await self.llm_service.compress(
                prompt,
                max_tokens=400,
                instruction="For each claim list supporting chunk ids or NONE:"
            )
        except Exception as e:
            logger.warning(f"Verification failed: {e}")
            return final_answer, False

        needs_hop = "NONE" in verification.upper()
        if not needs_hop:
            return final_answer, False

        logger.info("Performing targeted retrieval hop")

        candidate_terms = self._extract_candidate_terms(final_answer, selected_chunks)
        if not candidate_terms:
            return final_answer, False

        query_text = " ".join(candidate_terms[:5])
        scored_all = self.scoring_service.score_chunks(query_text, all_chunks)
        
        # Fix: Sort by rerank score before taking top extras
        scored_all_sorted = sorted(scored_all, key=lambda x: x.rerank, reverse=True)
        
        extras = []
        selected_ids = {chunk.id for chunk in selected_chunks}

        for scored_chunk in scored_all_sorted[:3]:
            if scored_chunk.id not in selected_ids:
                extras.append(scored_chunk)

        if not extras:
            return final_answer, False

        # Add extras and re-synthesize
        all_selected = selected_chunks + extras
        
        # Create digest and bookend
        evidence_digest = self.fid_service.create_evidence_digest(all_selected)
        bookend = self.fid_service.create_bookend_snippet()
        
        # Dynamic batching
        base_tokens = self.fid_service.token_estimator.estimate(f"USER QUERY: {user_query}\n\nEVIDENCE:\n")
        batches = self.fid_service.dynamic_batchify(all_selected, base_tokens)
        
        notes = await self.fid_service.batch_summarize_evidence(batches, user_query)
        updated_answer = await self.fid_service.synthesize_final_answer(notes, user_query, evidence_digest, bookend)

        return updated_answer, True

    def _extract_candidate_terms(self, answer: str, selected_chunks: List[ScoredChunk]) -> List[str]:
        all_selected_text = " ".join([chunk.text for chunk in selected_chunks])
        words_in_selected = set(w.lower() for w in all_selected_text.split())

        tokens = [w.lower().strip(".,()[]") for w in answer.split()]
        candidate_terms = [t for t in tokens if t not in words_in_selected and len(t) > 4]

        term_counts = Counter(candidate_terms)
        top_terms = [term for term, _ in term_counts.most_common(10)]
        logger.debug(f"Extracted {len(top_terms)} candidate terms for verification: {top_terms[:5]}...")
        return top_terms

# ---------------------------
# Main RAG Pipeline
# ---------------------------
@dataclass
class PipelineResult:
    final_answer: str
    selected_chunks: List[Dict[str, Any]]
    hopped: bool
    budgets: Dict[str, float]
    total_chunks: int
    selected_count: int
    metrics: Dict[str, Any]

class RAGPipeline:
    def __init__(self, config: Optional[RAGConfig] = None):
        self.config = config or RAGConfig()
        self.gpu_manager = GPUManager(self.config)
        
        # Initialize shared services
        self.shared_embedder = SharedEmbedderService(self.config, self.gpu_manager)
        self.token_estimator = TokenEstimator(self.config)
        
        # Initialize pipeline services
        self.facet_router = FacetRouter(self.config)
        self.chunk_pooler = ChunkPooler(self.config)
        self.scoring_service = ScoringService(self.config, self.gpu_manager, self.shared_embedder)
        self.chunk_selector = ChunkSelector(self.config, self.token_estimator)
        self.extractive_compressor = ExtractiveCompressor(self.config, self.shared_embedder)
        self.llm_service = LLMService(self.config)
        self.fid_service = FiDService(self.config, self.llm_service, self.token_estimator)
        self.self_verification_service = SelfVerificationService(
            self.config, self.llm_service, self.scoring_service, self.fid_service
        )

        logger.info("Enhanced RAG Pipeline initialized")

    async def run(self, user_query: str, essence: List[str], systems: List[str], 
                  app: List[str]) -> Dict[str, Any]:
        start_time = time.time()
        metrics = {"start_time": start_time}
        
        try:
            logger.info(f"Starting enhanced RAG pipeline for query: {user_query[:50]}...")

            # 1. Route query to facets
            logger.info("Phase 1: Routing query to facets")
            budgets = self.facet_router.route(user_query)
            metrics["facet_budgets"] = budgets

            # 2. Pool chunks
            logger.info("Phase 2: Pooling chunks")
            all_chunks = self.chunk_pooler.pool_chunks(essence, systems, app)
            if not all_chunks:
                return self._create_empty_result("No valid chunks provided")

            # 3. Score all chunks with pre-filtering
            logger.info("Phase 3: Scoring all chunks")
            scoring_start = time.time()
            scored_chunks = self.scoring_service.score_chunks(user_query, all_chunks)
            metrics["scoring_time"] = time.time() - scoring_start
            self.gpu_manager.clear_cache()

            # 4. Select top candidates for reranking
            logger.info("Phase 4: Selecting top candidates for reranking")
            scored_chunks_sorted = sorted(scored_chunks, key=lambda x: x.rerank, reverse=True)
            top_candidates = scored_chunks_sorted[:self.config.rerank_topn]

            # 5. Compute evidence budget
            evidence_budget_tokens = int(self.config.context_tokens * self.config.evidence_target_ratio)
            logger.info(f"Phase 5: Computed evidence budget: {evidence_budget_tokens} tokens")

            # 6. Select chunks with facet budgets
            logger.info("Phase 6: Selecting final chunks with facet budgets")
            selection_start = time.time()
            selected_chunks = self.chunk_selector.select_chunks(top_candidates, evidence_budget_tokens, budgets)
            metrics["selection_time"] = time.time() - selection_start

            if not selected_chunks:
                return self._create_empty_result("No chunks selected within token budget")

            # 7. Apply two-stage compression (gated by config)
            logger.info("Phase 7: Applying two-stage compression")
            compression_start = time.time()
            
            if not self.config.enable_extractive_compression and not self.config.enable_llm_compression:
                logger.info("Compression disabled via config; skipping extractive/LLM compression")
            
            for chunk in selected_chunks:
                compressed = chunk.text

                if self.config.enable_extractive_compression:
                    compressed = self.extractive_compressor.compress(chunk.text, user_query, num_sentences=3)

                if self.config.enable_llm_compression and len(compressed) > self.config.max_compressed_per_item * 4:  # Rough token estimate
                    try:
                        compressed = await self.llm_service.compress(
                            compressed,
                            self.config.max_compressed_per_item,
                            "Compress while preserving key facts and citations:"
                        )
                    except Exception as e:
                        logger.warning(f"LLM compression failed for {chunk.id}: {e}")

                chunk.chunk.compressed = compressed

            metrics["compression_time"] = time.time() - compression_start

            # 8. Create evidence digest and bookend
            logger.info("Phase 8: Creating evidence digest and bookend")
            evidence_digest = self.fid_service.create_evidence_digest(selected_chunks)
            bookend = self.fid_service.create_bookend_snippet()

            # 9. Dynamic FiD micro-batching
            logger.info("Phase 9: Dynamic FiD micro-batching and synthesis")
            fid_start = time.time()
            base_tokens = self.token_estimator.estimate(f"USER QUERY: {user_query}\n\nEVIDENCE:\n")
            batches = self.fid_service.dynamic_batchify(selected_chunks, base_tokens)
            notes = await self.fid_service.batch_summarize_evidence(batches, user_query)
            final_answer = await self.fid_service.synthesize_final_answer(notes, user_query, evidence_digest, bookend)
            metrics["fid_time"] = time.time() - fid_start

            # 10. Self-verification with sorted extras (optional)
            verify_start = time.time()
            if self.config.enable_verification:
                logger.info("Phase 10: Self-verification and potential retrieval hop")
                final_answer_updated, hopped = await self.self_verification_service.verify_and_maybe_hop(
                    final_answer, selected_chunks, all_chunks, user_query
                )
            else:
                logger.info("Phase 10: Self-verification disabled for speed")
                final_answer_updated, hopped = final_answer, False
            metrics["verification_time"] = time.time() - verify_start
            metrics["hopped"] = hopped

            # Calculate final metrics
            metrics["total_time"] = time.time() - start_time
            metrics["tokens_used"] = sum(self.token_estimator.estimate(chunk.chunk.compressed or chunk.text) 
                                       for chunk in selected_chunks)

            # Create result
            result = PipelineResult(
                final_answer=final_answer_updated,
                selected_chunks=[
                    {
                        "id": chunk.id,
                        "facet": chunk.facet,
                        "text": chunk.text,
                        "compressed": chunk.chunk.compressed,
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
                selected_count=len(selected_chunks),
                metrics=metrics
            )

            logger.info(f"Enhanced pipeline completed in {metrics['total_time']:.2f}s. Hopped: {hopped}")
            return self._result_to_dict(result)

        except Exception as e:
            logger.error(f"Pipeline execution failed: {e}", exc_info=True)
            return self._create_error_result(str(e))

    def _create_empty_result(self, message: str) -> Dict[str, Any]:
        return {
            "final_answer": f"No results: {message}",
            "selected_chunks": [],
            "hopped": False,
            "budgets": {},
            "total_chunks": 0,
            "selected_count": 0,
            "metrics": {}
        }

    def _create_error_result(self, error_message: str) -> Dict[str, Any]:
        return {
            "final_answer": f"Error: {error_message}",
            "selected_chunks": [],
            "hopped": False,
            "budgets": {},
            "total_chunks": 0,
            "selected_count": 0,
            "metrics": {}
        }

    def _result_to_dict(self, result: PipelineResult) -> Dict[str, Any]:
        return {
            "final_answer": result.final_answer,
            "selected_chunks": result.selected_chunks,
            "hopped": result.hopped,
            "budgets": result.budgets,
            "total_chunks": result.total_chunks,
            "selected_count": result.selected_count,
            "metrics": result.metrics
        }

# ---------------------------
# FastAPI Models
# ---------------------------
class QueryRequest(BaseModel):
    query: str
    essence: List[str]
    systems: List[str]
    application: List[str]
    mode: str # "openai" or "ollama"

class QueryResponse(BaseModel):
    final_answer: str
    selected_chunks: List[Dict[str, Any]]
    hopped: bool
    budgets: Dict[str, float]
    total_chunks: int
    selected_count: int
    metrics: Dict[str, Any]

# ---------------------------
# FastAPI Application
# ---------------------------
# Global pipeline instance
pipeline = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    global pipeline
    logger.info("Initializing RAG Pipeline...")
    config = RAGConfig()
    pipeline = RAGPipeline(config)
    
    # Model warmup to eliminate cold start
    if config.enable_model_warmup:
        try:
            logger.info("Warming up models...")
            warmup_start = time.time()
            # Warm up embedder
            _ = pipeline.shared_embedder.embed_texts(["warmup query"])
            # Warm up cross-encoder
            _ = pipeline.scoring_service.cross_encoder_service._get_reranker()
            warmup_time = time.time() - warmup_start
            logger.info(f"Model warmup completed in {warmup_time:.2f}s")
        except Exception as e:
            logger.warning(f"Model warmup failed: {e}")
    
    logger.info("RAG Pipeline ready!")
    yield
    # Shutdown (cleanup if needed)
    logger.info("Shutting down RAG Pipeline...")

app = FastAPI(
    title="Enhanced RAG Pipeline API",
    description="Complete budgeted RAG pipeline with all missing features implemented",
    version="2.0.0",
    lifespan=lifespan
)

@app.post("/query", response_model=QueryResponse)
async def process_query(request: QueryRequest, background_tasks: BackgroundTasks):
    """Process a RAG query with faceted evidence."""
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")
    
    # Update pipeline config based on mode
    if request.mode == "openai":
        pipeline.config.model_approach = "openai"
        pipeline.llm_service = LLMService(pipeline.config)
    elif request.mode == "ollama":
        pipeline.config.model_approach = "ollama"
        pipeline.llm_service = LLMService(pipeline.config)
    else:
        raise HTTPException(status_code=400, detail="Mode must be 'openai' or 'ollama'")
    
    try:
        result = await pipeline.run(
            request.query,
            request.essence,
            request.systems,
            request.application
        )
        
        # Log metrics in background
        background_tasks.add_task(log_query_metrics, request.query, result["metrics"])
        
        return QueryResponse(**result)
    
    except Exception as e:
        logger.error(f"Query processing failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "pipeline_ready": pipeline is not None}

@app.post("/query/demo")
async def demo_query(mode: str, background_tasks: BackgroundTasks):
    """Demo endpoint with hardcoded data for testing mode selection."""
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")
    
    try:
        # Load demo data
        essence, systems, application = load_data_from_json()
        
        # Create demo request
        request = QueryRequest(
            query="How has context engineering enhanced my capability when building RAG pipelines?",
            essence=essence,
            systems=systems,
            application=application,
            mode=mode
        )
        
        return await process_query(request, background_tasks)
        
    except Exception as e:
        logger.error(f"Demo query failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/config")
async def get_config():
    """Get current pipeline configuration."""
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")
    
    return {
        "model_approach": pipeline.config.model_approach,
        "embedding_model": pipeline.config.embedding_model_name,
        "reranker_model": pipeline.config.reranker_model_name,
        "llm_model": pipeline.config.llm_model if pipeline.config.model_approach == "openai" else pipeline.config.ollama_model,
        "context_tokens": pipeline.config.context_tokens,
        "evidence_target_ratio": pipeline.config.evidence_target_ratio,
        "candidate_pool": pipeline.config.candidate_pool,
        "rerank_topn": pipeline.config.rerank_topn
    }

def log_query_metrics(query: str, metrics: Dict[str, Any]):
    """Log query metrics for monitoring."""
    logger.info(f"Query metrics - Query: {query[:50]}... | "
               f"Total time: {metrics.get('total_time', 0):.2f}s | "
               f"Tokens used: {metrics.get('tokens_used', 0)} | "
               f"Hopped: {metrics.get('hopped', False)} | "
               f"Scoring: {metrics.get('scoring_time', 0):.2f}s | "
               f"Selection: {metrics.get('selection_time', 0):.2f}s | "
               f"Compression: {metrics.get('compression_time', 0):.2f}s | "
               f"FiD: {metrics.get('fid_time', 0):.2f}s | "
               f"Verification: {metrics.get('verification_time', 0):.2f}s")

# ---------------------------
# CLI Demo
# ---------------------------
def load_data_from_json(json_path: str = "hyde_response.json") -> Tuple[List[str], List[str], List[str]]:
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        essence = data.get("essence", [])
        systems = data.get("systems", [])
        application = data.get("app", [])
        
        return essence, systems, application
    except Exception as e:
        raise ValueError(f"Failed to load data from {json_path}: {e}")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)
    
