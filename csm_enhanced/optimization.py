"""
Optimization module for CSM inference.

Provides analytical optimization tools for:
- Inference configuration and bottleneck analysis
- Memory estimation and allocation
- Sampling strategy optimization
- KV cache optimization
- Batch processing optimization

All calculations are analytical (no external dependencies).
"""

import math
from typing import Dict, List, Optional, Tuple


# Default configs matching Llama 3.2 1B (backbone) and 100M (decoder)
DEFAULT_BACKBONE = {
    "num_layers": 16,
    "num_heads": 32,
    "num_kv_heads": 8,
    "embed_dim": 2048,
    "intermediate_dim": 8192,
    "max_seq_len": 2048,
}

DEFAULT_DECODER = {
    "num_layers": 4,
    "num_heads": 8,
    "num_kv_heads": 2,
    "embed_dim": 1024,
    "intermediate_dim": 8192,
    "max_seq_len": 2048,
}


class InferenceOptimizer:
    """Optimize CSM inference configuration."""

    def __init__(
        self,
        backbone_config: Optional[Dict] = None,
        decoder_config: Optional[Dict] = None,
        audio_vocab_size: int = 2051,
        num_codebooks: int = 32,
    ):
        self.backbone = backbone_config or DEFAULT_BACKBONE.copy()
        self.decoder = decoder_config or DEFAULT_DECODER.copy()
        self.audio_vocab_size = audio_vocab_size
        self.num_codebooks = num_codebooks

    def optimize_generation_params(self, target_quality: str = "balanced") -> Dict:
        """
        Recommend generation parameters for target quality level.

        Args:
            target_quality: One of "precise", "balanced", "diverse", "creative"

        Returns:
            Dict with temperature, topk, max_audio_length_ms
        """
        presets = {
            "precise": {"temperature": 0.6, "topk": 25, "max_audio_length_ms": 15000},
            "balanced": {"temperature": 0.8, "topk": 50, "max_audio_length_ms": 20000},
            "diverse": {"temperature": 1.0, "topk": 100, "max_audio_length_ms": 20000},
            "creative": {"temperature": 1.2, "topk": 200, "max_audio_length_ms": 25000},
        }

        if target_quality not in presets:
            raise ValueError(f"Unknown quality preset: {target_quality}")

        result = presets[target_quality].copy()
        result["quality_preset"] = target_quality
        result["rationale"] = self._get_quality_rationale(target_quality)
        return result

    def _get_quality_rationale(self, preset: str) -> str:
        rationales = {
            "precise": "Low temperature (0.6) and top-k (25) for deterministic, clear speech",
            "balanced": "Moderate temperature (0.8) and top-k (50) for natural-sounding speech",
            "diverse": "Higher temperature (1.0) and top-k (100) for varied prosody",
            "creative": "High temperature (1.2) and top-k (200) for expressive, experimental speech",
        }
        return rationales[preset]

    def estimate_generation_time(
        self,
        text_length: int = 50,
        num_context_segments: int = 2,
        gpu_tflops: float = 312.0,
    ) -> Dict:
        """
        Estimate generation time for a single utterance.

        Args:
            text_length: Number of text tokens
            num_context_segments: Number of audio context segments
            gpu_tflops: GPU compute throughput (A100 = 312 TFLOPS for FP16)

        Returns:
            Dict with prefill_time_ms, decode_time_per_frame_ms, total_estimated_ms
        """
        # Context: ~80ms per audio frame at 12.5 frames/sec
        # Assume each context segment = ~60 frames (5 seconds)
        context_audio_tokens = num_context_segments * 60 * self.num_codebooks
        total_context_tokens = text_length + context_audio_tokens

        # Prefill: backbone processes all context
        # FLOPs per token ≈ 2 * num_params * seq_len
        backbone_params = self._estimate_backbone_params()
        prefill_flops = 2 * backbone_params * total_context_tokens
        prefill_time_ms = (prefill_flops / (gpu_tflops * 1e12)) * 1000

        # Decode: per-frame cost
        # Backbone: 1 codebook0 token
        # Decoder: 31 codebooks sequentially
        backbone_decode_flops = 2 * backbone_params
        decoder_params = self._estimate_decoder_params()
        decoder_decode_flops = 2 * decoder_params * 31  # 31 sequential codebooks

        total_decode_flops = backbone_decode_flops + decoder_decode_flops
        decode_time_per_frame_ms = (total_decode_flops / (gpu_tflops * 1e12)) * 1000

        # Estimate total for 100 frames (8 seconds of audio)
        estimated_frames = 100
        total_estimated_ms = prefill_time_ms + (decode_time_per_frame_ms * estimated_frames)

        return {
            "prefill_time_ms": round(prefill_time_ms, 2),
            "decode_time_per_frame_ms": round(decode_time_per_frame_ms, 2),
            "estimated_frames": estimated_frames,
            "total_estimated_ms": round(total_estimated_ms, 2),
            "realtime_factor": round(
                total_estimated_ms / (estimated_frames * 80), 2
            ),  # 80ms per frame
        }

    def _estimate_backbone_params(self) -> int:
        """Estimate backbone parameter count."""
        embed_dim = self.backbone["embed_dim"]
        intermediate_dim = self.backbone["intermediate_dim"]
        num_layers = self.backbone["num_layers"]

        # Attention params per layer
        attn_params = 4 * embed_dim * embed_dim  # QKV + output projection

        # FFN params per layer
        ffn_params = 2 * embed_dim * intermediate_dim  # up + down projection

        # Total transformer params
        transformer_params = num_layers * (attn_params + ffn_params)

        # Embeddings + heads (approximate)
        other_params = 128256 * embed_dim + 2051 * embed_dim + embed_dim * 2051

        return transformer_params + other_params

    def _estimate_decoder_params(self) -> int:
        """Estimate decoder parameter count."""
        embed_dim = self.decoder["embed_dim"]
        intermediate_dim = self.decoder["intermediate_dim"]
        num_layers = self.decoder["num_layers"]

        attn_params = 4 * embed_dim * embed_dim
        ffn_params = 2 * embed_dim * intermediate_dim
        transformer_params = num_layers * (attn_params + ffn_params)

        # Audio embeddings + heads
        other_params = 31 * 1024 * 2051 + 2048 * 1024  # projection

        return transformer_params + other_params

    def analyze_autoregressive_bottleneck(self) -> Dict:
        """
        Analyze the autoregressive bottleneck in CSM generation.

        CSM generates 32 codebooks per frame:
        - Codebook 0: sampled from backbone (parallel with next frame's codebook 0)
        - Codebooks 1-31: sampled sequentially from decoder

        Returns:
            Dict analyzing sequential bottleneck
        """
        # Decoder processes 31 codebooks sequentially per frame
        sequential_steps_per_frame = self.num_codebooks - 1

        # Each step requires decoder forward pass
        decoder_params = self._estimate_decoder_params()

        # Memory bandwidth bottleneck: loading decoder weights repeatedly
        decoder_weight_bytes = decoder_params * 2  # FP16
        decoder_weight_mb = decoder_weight_bytes / (1024**2)

        return {
            "bottleneck": "sequential_decoder_codebooks",
            "sequential_steps_per_frame": sequential_steps_per_frame,
            "parallel_steps_per_frame": 1,  # codebook 0 from backbone
            "decoder_params": decoder_params,
            "decoder_weight_mb": round(decoder_weight_mb, 2),
            "optimization_opportunity": "Speculative decoding or multi-codebook prediction per step",
            "theoretical_speedup_limit": round(sequential_steps_per_frame / 1, 2),
        }

    def recommend_sequence_length(
        self,
        text_length: int = 50,
        context_segments: int = 2,
        avg_segment_audio_ms: int = 5000,
    ) -> Dict:
        """
        Recommend max sequence length for generation.

        Args:
            text_length: Number of text tokens
            context_segments: Number of audio context segments
            avg_segment_audio_ms: Average audio duration per segment (ms)

        Returns:
            Dict with context_tokens, generation_budget, recommended_max_audio_ms
        """
        # Audio frames per segment: ~12.5 frames/sec
        frames_per_segment = int(avg_segment_audio_ms / 80)
        context_audio_tokens = context_segments * frames_per_segment * self.num_codebooks
        context_tokens = text_length + context_audio_tokens

        # Leave budget for generation
        max_seq_len = self.backbone["max_seq_len"]
        generation_budget = max_seq_len - context_tokens

        # Convert to audio duration
        generation_frames = generation_budget // self.num_codebooks
        recommended_max_audio_ms = generation_frames * 80

        return {
            "context_tokens": context_tokens,
            "generation_budget_tokens": max(0, generation_budget),
            "generation_frames": max(0, generation_frames),
            "recommended_max_audio_ms": max(0, recommended_max_audio_ms),
            "max_seq_len": max_seq_len,
            "utilization_ratio": round(context_tokens / max_seq_len, 2),
        }


class MemoryOptimizer:
    """Analyze and optimize memory usage."""

    def __init__(
        self,
        backbone_config: Optional[Dict] = None,
        decoder_config: Optional[Dict] = None,
        audio_vocab_size: int = 2051,
        num_codebooks: int = 32,
    ):
        self.backbone = backbone_config or DEFAULT_BACKBONE.copy()
        self.decoder = decoder_config or DEFAULT_DECODER.copy()
        self.audio_vocab_size = audio_vocab_size
        self.num_codebooks = num_codebooks

    def estimate_model_memory(self, dtype_bytes: int = 2) -> Dict:
        """
        Estimate model parameter memory.

        Args:
            dtype_bytes: Bytes per parameter (2 for FP16, 4 for FP32)

        Returns:
            Dict with memory breakdown in MB
        """
        # Backbone parameters
        backbone_embed_dim = self.backbone["embed_dim"]
        backbone_intermediate = self.backbone["intermediate_dim"]
        backbone_layers = self.backbone["num_layers"]

        # Attention: 4 projections (Q, K, V, O)
        backbone_attn = backbone_layers * 4 * backbone_embed_dim * backbone_embed_dim

        # FFN: up + down projection
        backbone_ffn = backbone_layers * 2 * backbone_embed_dim * backbone_intermediate

        # Embeddings
        text_embed = 128256 * backbone_embed_dim
        audio_embed = 2051 * self.num_codebooks * backbone_embed_dim

        # Heads
        codebook0_head = backbone_embed_dim * self.audio_vocab_size
        audio_head = (self.num_codebooks - 1) * 1024 * self.audio_vocab_size

        # Projection
        projection = backbone_embed_dim * 1024

        backbone_total = (
            backbone_attn
            + backbone_ffn
            + text_embed
            + audio_embed
            + codebook0_head
            + projection
        )

        # Decoder parameters
        decoder_embed_dim = self.decoder["embed_dim"]
        decoder_intermediate = self.decoder["intermediate_dim"]
        decoder_layers = self.decoder["num_layers"]

        decoder_attn = decoder_layers * 4 * decoder_embed_dim * decoder_embed_dim
        decoder_ffn = decoder_layers * 2 * decoder_embed_dim * decoder_intermediate

        decoder_total = decoder_attn + decoder_ffn + audio_head

        # Convert to MB
        backbone_mb = (backbone_total * dtype_bytes) / (1024**2)
        decoder_mb = (decoder_total * dtype_bytes) / (1024**2)
        embeddings_mb = ((text_embed + audio_embed) * dtype_bytes) / (1024**2)
        heads_mb = ((codebook0_head + audio_head + projection) * dtype_bytes) / (1024**2)

        return {
            "backbone_mb": round(backbone_mb, 2),
            "decoder_mb": round(decoder_mb, 2),
            "embeddings_mb": round(embeddings_mb, 2),
            "heads_mb": round(heads_mb, 2),
            "total_mb": round(backbone_mb + decoder_mb + embeddings_mb + heads_mb, 2),
            "dtype_bytes": dtype_bytes,
        }

    def estimate_kv_cache_memory(
        self, seq_len: int = 512, batch_size: int = 1, dtype_bytes: int = 2
    ) -> Dict:
        """
        Estimate KV cache memory.

        Args:
            seq_len: Sequence length
            batch_size: Batch size
            dtype_bytes: Bytes per element (2 for FP16)

        Returns:
            Dict with KV cache memory in MB
        """
        # Backbone KV cache: (batch, num_kv_heads, seq_len, head_dim)
        backbone_kv_heads = self.backbone["num_kv_heads"]
        backbone_embed_dim = self.backbone["embed_dim"]
        backbone_num_heads = self.backbone["num_heads"]
        backbone_head_dim = backbone_embed_dim // backbone_num_heads
        backbone_layers = self.backbone["num_layers"]

        # 2 for K and V
        backbone_cache_elements = (
            2 * batch_size * backbone_kv_heads * seq_len * backbone_head_dim * backbone_layers
        )
        backbone_cache_mb = (backbone_cache_elements * dtype_bytes) / (1024**2)

        # Decoder KV cache: typically only stores num_codebooks tokens (resets per frame)
        decoder_kv_heads = self.decoder["num_kv_heads"]
        decoder_embed_dim = self.decoder["embed_dim"]
        decoder_num_heads = self.decoder["num_heads"]
        decoder_head_dim = decoder_embed_dim // decoder_num_heads
        decoder_layers = self.decoder["num_layers"]

        # Decoder cache is smaller: only stores current frame's codebooks
        decoder_seq_len = self.num_codebooks
        decoder_cache_elements = (
            2 * batch_size * decoder_kv_heads * decoder_seq_len * decoder_head_dim * decoder_layers
        )
        decoder_cache_mb = (decoder_cache_elements * dtype_bytes) / (1024**2)

        return {
            "backbone_cache_mb": round(backbone_cache_mb, 2),
            "decoder_cache_mb": round(decoder_cache_mb, 2),
            "total_cache_mb": round(backbone_cache_mb + decoder_cache_mb, 2),
            "seq_len": seq_len,
            "batch_size": batch_size,
            "dtype_bytes": dtype_bytes,
        }

    def estimate_activation_memory(
        self, seq_len: int = 512, batch_size: int = 1, dtype_bytes: int = 2
    ) -> Dict:
        """
        Estimate activation memory during forward pass.

        Args:
            seq_len: Sequence length
            batch_size: Batch size
            dtype_bytes: Bytes per element

        Returns:
            Dict with activation memory in MB
        """
        # Backbone activations
        backbone_embed_dim = self.backbone["embed_dim"]
        backbone_intermediate = self.backbone["intermediate_dim"]
        backbone_layers = self.backbone["num_layers"]

        # Per-layer: embeddings + attention + FFN intermediate
        backbone_layer_activations = batch_size * seq_len * (
            backbone_embed_dim + backbone_embed_dim + backbone_intermediate
        )
        backbone_total = backbone_layer_activations * backbone_layers
        backbone_mb = (backbone_total * dtype_bytes) / (1024**2)

        # Decoder activations (smaller sequence length)
        decoder_embed_dim = self.decoder["embed_dim"]
        decoder_intermediate = self.decoder["intermediate_dim"]
        decoder_layers = self.decoder["num_layers"]
        decoder_seq_len = self.num_codebooks

        decoder_layer_activations = batch_size * decoder_seq_len * (
            decoder_embed_dim + decoder_embed_dim + decoder_intermediate
        )
        decoder_total = decoder_layer_activations * decoder_layers
        decoder_mb = (decoder_total * dtype_bytes) / (1024**2)

        return {
            "backbone_activations_mb": round(backbone_mb, 2),
            "decoder_activations_mb": round(decoder_mb, 2),
            "total_activations_mb": round(backbone_mb + decoder_mb, 2),
            "seq_len": seq_len,
            "batch_size": batch_size,
        }

    def recommend_batch_size(
        self, gpu_memory_gb: float = 24.0, dtype_bytes: int = 2, seq_len: int = 512
    ) -> Dict:
        """
        Recommend max batch size for given GPU memory.

        Args:
            gpu_memory_gb: Available GPU memory in GB
            dtype_bytes: Bytes per parameter/activation
            seq_len: Target sequence length

        Returns:
            Dict with max_batch_size and memory breakdown
        """
        gpu_memory_mb = gpu_memory_gb * 1024

        # Model memory (fixed)
        model_mem = self.estimate_model_memory(dtype_bytes)
        model_mb = model_mem["total_mb"]

        # Per-batch memory: KV cache + activations
        kv_cache_single = self.estimate_kv_cache_memory(seq_len, 1, dtype_bytes)
        activations_single = self.estimate_activation_memory(seq_len, 1, dtype_bytes)
        per_batch_mb = kv_cache_single["total_cache_mb"] + activations_single["total_activations_mb"]

        # Reserve 20% for overhead
        usable_memory_mb = gpu_memory_mb * 0.8
        available_for_batch = usable_memory_mb - model_mb

        # Calculate max batch size
        max_batch_size = max(1, int(available_for_batch / per_batch_mb))

        return {
            "max_batch_size": max_batch_size,
            "gpu_memory_gb": gpu_memory_gb,
            "model_memory_mb": round(model_mb, 2),
            "per_batch_memory_mb": round(per_batch_mb, 2),
            "total_memory_mb": round(model_mb + (per_batch_mb * max_batch_size), 2),
            "memory_utilization": round(
                (model_mb + (per_batch_mb * max_batch_size)) / gpu_memory_mb, 2
            ),
        }


class SamplingOptimizer:
    """Optimize sampling strategies for CSM."""

    def __init__(self, audio_vocab_size: int = 2051, num_codebooks: int = 32):
        self.audio_vocab_size = audio_vocab_size
        self.num_codebooks = num_codebooks

    def analyze_temperature_impact(
        self, temperatures: List[float] = None
    ) -> List[Dict]:
        """
        Analyze impact of temperature on sampling diversity.

        Args:
            temperatures: List of temperature values to analyze

        Returns:
            List of dicts with temperature analysis
        """
        if temperatures is None:
            temperatures = [0.5, 0.7, 0.9, 1.0, 1.2]

        results = []
        for temp in temperatures:
            # Entropy estimate: H ≈ log(vocab_size) * temperature_factor
            # Higher temperature → flatter distribution → higher entropy
            max_entropy = math.log2(self.audio_vocab_size)
            estimated_entropy = max_entropy * min(temp, 1.0)

            # Diversity score: higher temp → more diverse samples
            diversity_score = min(1.0, temp / 1.5)

            # Quality tradeoff: optimal around 0.8-1.0
            optimal_temp = 0.9
            quality_tradeoff = 1.0 - abs(temp - optimal_temp) / 2.0

            results.append(
                {
                    "temperature": temp,
                    "entropy_estimate": round(estimated_entropy, 2),
                    "diversity_score": round(diversity_score, 2),
                    "quality_tradeoff": round(max(0.0, quality_tradeoff), 2),
                    "recommendation": self._get_temp_recommendation(temp),
                }
            )

        return results

    def _get_temp_recommendation(self, temp: float) -> str:
        if temp < 0.7:
            return "Very conservative, may sound robotic"
        elif temp < 0.9:
            return "Conservative, clear and stable"
        elif temp < 1.1:
            return "Balanced, natural-sounding"
        elif temp < 1.3:
            return "Creative, more varied prosody"
        else:
            return "Highly creative, may be unstable"

    def analyze_topk_impact(self, topk_values: List[int] = None) -> List[Dict]:
        """
        Analyze impact of top-k on sampling.

        Args:
            topk_values: List of top-k values to analyze

        Returns:
            List of dicts with top-k analysis
        """
        if topk_values is None:
            topk_values = [10, 25, 50, 100, 200]

        results = []
        for topk in topk_values:
            # Coverage: fraction of vocab accessible
            coverage_ratio = min(1.0, topk / self.audio_vocab_size)

            # Diversity estimate: more options → more diverse
            diversity_estimate = math.log2(topk) / math.log2(self.audio_vocab_size)

            results.append(
                {
                    "topk": topk,
                    "coverage_ratio": round(coverage_ratio, 3),
                    "diversity_estimate": round(diversity_estimate, 2),
                    "recommendation": self._get_topk_recommendation(topk),
                }
            )

        return results

    def _get_topk_recommendation(self, topk: int) -> str:
        if topk < 25:
            return "Very constrained, deterministic output"
        elif topk < 75:
            return "Moderate constraint, balanced quality"
        elif topk < 150:
            return "Less constrained, more variability"
        else:
            return "Minimal constraint, high diversity"

    def recommend_sampling_strategy(self, task: str = "conversation") -> Dict:
        """
        Recommend sampling strategy for specific task.

        Args:
            task: One of "conversation", "narration", "singing", "precise"

        Returns:
            Dict with temperature, topk, rationale
        """
        strategies = {
            "conversation": {
                "temperature": 0.9,
                "topk": 75,
                "rationale": "Balanced naturalness with stability for conversational speech",
            },
            "narration": {
                "temperature": 0.7,
                "topk": 50,
                "rationale": "Clear, consistent tone for narration and audiobooks",
            },
            "singing": {
                "temperature": 1.1,
                "topk": 150,
                "rationale": "Higher variance for expressive musical performance",
            },
            "precise": {
                "temperature": 0.6,
                "topk": 25,
                "rationale": "Low variance for precise, reproducible speech",
            },
        }

        if task not in strategies:
            raise ValueError(f"Unknown task: {task}")

        result = strategies[task].copy()
        result["task"] = task
        return result

    def analyze_codebook_sampling(self) -> Dict:
        """
        Analyze sampling differences between codebook0 (backbone) and codebooks 1-31 (decoder).

        Returns:
            Dict analyzing two-stage sampling
        """
        return {
            "codebook0_source": "backbone",
            "codebook0_description": "Primary acoustic features from 1B parameter model",
            "codebooks_1_31_source": "decoder",
            "codebooks_1_31_description": "Refinement features from 100M parameter model, conditioned on codebook0",
            "sampling_stages": 2,
            "total_samples_per_frame": self.num_codebooks,
            "backbone_samples_per_frame": 1,
            "decoder_samples_per_frame": self.num_codebooks - 1,
            "dependency": "Codebooks 1-31 are conditioned on codebook0",
            "optimization_note": "Codebook0 can be generated in parallel across frames; codebooks 1-31 are sequential",
        }


class CacheOptimizer:
    """Optimize KV cache usage."""

    def __init__(
        self,
        backbone_config: Optional[Dict] = None,
        decoder_config: Optional[Dict] = None,
        num_codebooks: int = 32,
    ):
        self.backbone = backbone_config or DEFAULT_BACKBONE.copy()
        self.decoder = decoder_config or DEFAULT_DECODER.copy()
        self.num_codebooks = num_codebooks

    def analyze_cache_strategy(self) -> Dict:
        """
        Analyze KV cache strategy in CSM.

        Returns:
            Dict explaining cache usage pattern
        """
        return {
            "backbone_cache_strategy": "persistent",
            "backbone_cache_description": "Accumulates context (text + audio) across entire sequence",
            "backbone_cache_max_tokens": self.backbone["max_seq_len"],
            "decoder_cache_strategy": "reset_per_frame",
            "decoder_cache_description": "Stores only current frame's codebooks (resets each frame)",
            "decoder_cache_max_tokens": self.num_codebooks,
            "memory_efficiency": "Decoder cache is constant size regardless of generation length",
            "implication": "Long generations scale memory primarily through backbone cache",
        }

    def estimate_cache_utilization(
        self, context_tokens: int = 200, generation_frames: int = 100
    ) -> Dict:
        """
        Estimate cache utilization during generation.

        Args:
            context_tokens: Number of context tokens (text + audio)
            generation_frames: Number of frames to generate

        Returns:
            Dict with utilization analysis
        """
        # Backbone cache grows with generation
        backbone_tokens_start = context_tokens
        backbone_tokens_end = context_tokens + (generation_frames * 1)  # 1 codebook0 per frame
        backbone_utilization_start = backbone_tokens_start / self.backbone["max_seq_len"]
        backbone_utilization_end = min(1.0, backbone_tokens_end / self.backbone["max_seq_len"])

        # Decoder cache is constant
        decoder_tokens = self.num_codebooks
        decoder_utilization = decoder_tokens / self.decoder["max_seq_len"]

        return {
            "context_tokens": context_tokens,
            "generation_frames": generation_frames,
            "backbone_tokens_start": backbone_tokens_start,
            "backbone_tokens_end": backbone_tokens_end,
            "backbone_utilization_start": round(backbone_utilization_start, 3),
            "backbone_utilization_end": round(backbone_utilization_end, 3),
            "decoder_tokens": decoder_tokens,
            "decoder_utilization": round(decoder_utilization, 3),
            "cache_growth_pattern": "linear with generation length (backbone only)",
        }

    def optimize_cache_allocation(
        self, max_memory_mb: int = 1024, dtype_bytes: int = 2
    ) -> Dict:
        """
        Optimize cache allocation for given memory budget.

        Args:
            max_memory_mb: Maximum memory budget for caches
            dtype_bytes: Bytes per element

        Returns:
            Dict with optimal configuration
        """
        # Calculate per-token memory cost for backbone cache
        backbone_kv_heads = self.backbone["num_kv_heads"]
        backbone_embed_dim = self.backbone["embed_dim"]
        backbone_num_heads = self.backbone["num_heads"]
        backbone_head_dim = backbone_embed_dim // backbone_num_heads
        backbone_layers = self.backbone["num_layers"]

        # 2 for K and V
        backbone_bytes_per_token = (
            2 * backbone_kv_heads * backbone_head_dim * backbone_layers * dtype_bytes
        )

        # Decoder cache is fixed
        decoder_kv_heads = self.decoder["num_kv_heads"]
        decoder_embed_dim = self.decoder["embed_dim"]
        decoder_num_heads = self.decoder["num_heads"]
        decoder_head_dim = decoder_embed_dim // decoder_num_heads
        decoder_layers = self.decoder["num_layers"]

        decoder_cache_bytes = (
            2
            * decoder_kv_heads
            * self.num_codebooks
            * decoder_head_dim
            * decoder_layers
            * dtype_bytes
        )
        decoder_cache_mb = decoder_cache_bytes / (1024**2)

        # Available memory for backbone cache
        available_mb = max_memory_mb - decoder_cache_mb
        available_bytes = available_mb * (1024**2)

        # Calculate optimal sequence length
        optimal_seq_len = int(available_bytes / backbone_bytes_per_token)
        optimal_seq_len = min(optimal_seq_len, self.backbone["max_seq_len"])

        return {
            "max_memory_mb": max_memory_mb,
            "decoder_cache_mb": round(decoder_cache_mb, 2),
            "available_for_backbone_mb": round(available_mb, 2),
            "optimal_seq_len": optimal_seq_len,
            "bytes_per_token": backbone_bytes_per_token,
            "batch_size": 1,
            "recommendation": f"Use max sequence length of {optimal_seq_len} tokens",
        }

    def analyze_cache_reuse(
        self, num_generations: int = 5, shared_context_tokens: int = 200
    ) -> Dict:
        """
        Analyze cache reuse across multiple generations with shared context.

        Args:
            num_generations: Number of generations sharing context
            shared_context_tokens: Number of shared context tokens

        Returns:
            Dict with cache reuse analysis
        """
        # Calculate backbone cache for shared context
        backbone_kv_heads = self.backbone["num_kv_heads"]
        backbone_embed_dim = self.backbone["embed_dim"]
        backbone_num_heads = self.backbone["num_heads"]
        backbone_head_dim = backbone_embed_dim // backbone_num_heads
        backbone_layers = self.backbone["num_layers"]

        shared_cache_elements = (
            2
            * backbone_kv_heads
            * shared_context_tokens
            * backbone_head_dim
            * backbone_layers
        )
        shared_cache_bytes = shared_cache_elements * 2  # FP16
        reusable_cache_mb = shared_cache_bytes / (1024**2)

        # Without reuse: recompute context every time
        total_without_reuse_mb = reusable_cache_mb * num_generations

        # With reuse: compute once, reuse across generations
        total_with_reuse_mb = reusable_cache_mb

        savings_mb = total_without_reuse_mb - total_with_reuse_mb
        savings_per_generation = savings_mb / num_generations

        return {
            "num_generations": num_generations,
            "shared_context_tokens": shared_context_tokens,
            "reusable_cache_mb": round(reusable_cache_mb, 2),
            "total_without_reuse_mb": round(total_without_reuse_mb, 2),
            "total_with_reuse_mb": round(total_with_reuse_mb, 2),
            "savings_mb": round(savings_mb, 2),
            "savings_per_generation": round(savings_per_generation, 2),
            "savings_ratio": round((num_generations - 1) / num_generations, 2),
        }


class BatchOptimizer:
    """Optimize batch processing for multiple generations."""

    def __init__(
        self,
        backbone_config: Optional[Dict] = None,
        decoder_config: Optional[Dict] = None,
        audio_vocab_size: int = 2051,
        num_codebooks: int = 32,
    ):
        self.backbone = backbone_config or DEFAULT_BACKBONE.copy()
        self.decoder = decoder_config or DEFAULT_DECODER.copy()
        self.audio_vocab_size = audio_vocab_size
        self.num_codebooks = num_codebooks
        self.memory_optimizer = MemoryOptimizer(
            backbone_config, decoder_config, audio_vocab_size, num_codebooks
        )

    def optimize_batch_generation(
        self, num_utterances: int = 4, gpu_memory_gb: float = 24.0
    ) -> Dict:
        """
        Optimize batch size for generating multiple utterances.

        Args:
            num_utterances: Number of utterances to generate
            gpu_memory_gb: Available GPU memory

        Returns:
            Dict with batch recommendation
        """
        # Get max batch size from memory optimizer
        memory_rec = self.memory_optimizer.recommend_batch_size(gpu_memory_gb)
        max_batch_size = memory_rec["max_batch_size"]

        # Recommend batch size based on utterances
        recommended_batch = min(num_utterances, max_batch_size)

        # Estimate speedup from batching
        # Batching amortizes model weight loading
        sequential_time = num_utterances * 1.0
        parallel_batches = math.ceil(num_utterances / recommended_batch)
        batched_time = parallel_batches * 1.1  # 10% overhead per batch

        speedup = sequential_time / batched_time

        # Memory estimate
        per_batch_mem = memory_rec["per_batch_memory_mb"]
        total_mem = memory_rec["model_memory_mb"] + (per_batch_mem * recommended_batch)

        return {
            "num_utterances": num_utterances,
            "recommended_batch_size": recommended_batch,
            "max_batch_size": max_batch_size,
            "estimated_memory_mb": round(total_mem, 2),
            "estimated_speedup": round(speedup, 2),
            "parallel_batches": parallel_batches,
            "gpu_memory_gb": gpu_memory_gb,
        }

    def analyze_context_sharing(
        self, num_speakers: int = 2, shared_context_ratio: float = 0.5
    ) -> Dict:
        """
        Analyze benefits of sharing context across generations.

        Args:
            num_speakers: Number of speakers in conversation
            shared_context_ratio: Fraction of context that is shared

        Returns:
            Dict with context sharing analysis
        """
        # Assume typical context size
        typical_text_tokens = 100
        typical_audio_tokens = 60 * self.num_codebooks * num_speakers  # 60 frames per speaker

        total_context_tokens = typical_text_tokens + typical_audio_tokens
        shared_tokens = int(total_context_tokens * shared_context_ratio)
        unique_tokens_per_speaker = total_context_tokens - shared_tokens

        # Memory savings from sharing
        backbone_kv_heads = self.backbone["num_kv_heads"]
        backbone_embed_dim = self.backbone["embed_dim"]
        backbone_num_heads = self.backbone["num_heads"]
        backbone_head_dim = backbone_embed_dim // backbone_num_heads
        backbone_layers = self.backbone["num_layers"]

        bytes_per_token = 2 * backbone_kv_heads * backbone_head_dim * backbone_layers * 2  # FP16

        # Without sharing: each speaker has full context
        total_without_sharing = num_speakers * total_context_tokens * bytes_per_token

        # With sharing: shared context computed once
        total_with_sharing = (
            shared_tokens + (num_speakers * unique_tokens_per_speaker)
        ) * bytes_per_token

        savings_ratio = 1.0 - (total_with_sharing / total_without_sharing)

        return {
            "num_speakers": num_speakers,
            "shared_context_ratio": shared_context_ratio,
            "total_context_tokens": total_context_tokens,
            "shared_tokens": shared_tokens,
            "unique_tokens_per_speaker": unique_tokens_per_speaker,
            "memory_savings_ratio": round(savings_ratio, 3),
            "recommendation": "Reuse KV cache for shared context across speakers",
        }

    def estimate_throughput(
        self, batch_size: int = 1, gpu_tflops: float = 312.0
    ) -> Dict:
        """
        Estimate generation throughput.

        Args:
            batch_size: Batch size
            gpu_tflops: GPU compute throughput (A100 = 312 TFLOPS)

        Returns:
            Dict with throughput estimates
        """
        # Estimate FLOPs per frame
        backbone_embed_dim = self.backbone["embed_dim"]
        backbone_intermediate = self.backbone["intermediate_dim"]
        backbone_layers = self.backbone["num_layers"]

        # Backbone: attention + FFN per layer
        backbone_flops_per_token = 2 * backbone_layers * (
            4 * backbone_embed_dim * backbone_embed_dim
            + 2 * backbone_embed_dim * backbone_intermediate
        )

        # Decoder: 31 sequential steps
        decoder_embed_dim = self.decoder["embed_dim"]
        decoder_intermediate = self.decoder["intermediate_dim"]
        decoder_layers = self.decoder["num_layers"]

        decoder_flops_per_token = 2 * decoder_layers * (
            4 * decoder_embed_dim * decoder_embed_dim
            + 2 * decoder_embed_dim * decoder_intermediate
        )

        # Per frame: 1 backbone + 31 decoder
        total_flops_per_frame = (
            backbone_flops_per_token + (31 * decoder_flops_per_token)
        ) * batch_size

        # Time per frame
        time_per_frame_s = total_flops_per_frame / (gpu_tflops * 1e12)

        # Throughput
        frames_per_second = 1.0 / time_per_frame_s
        audio_seconds_per_second = frames_per_second * 0.08  # 80ms per frame
        realtime_factor = audio_seconds_per_second

        return {
            "batch_size": batch_size,
            "gpu_tflops": gpu_tflops,
            "frames_per_second": round(frames_per_second, 2),
            "audio_seconds_per_second": round(audio_seconds_per_second, 2),
            "realtime_factor": round(realtime_factor, 2),
            "time_per_frame_ms": round(time_per_frame_s * 1000, 2),
        }

    def recommend_pipeline_config(
        self, num_utterances: int = 10, max_latency_ms: int = 5000
    ) -> Dict:
        """
        Recommend pipeline configuration for multi-utterance generation.

        Args:
            num_utterances: Number of utterances to generate
            max_latency_ms: Maximum acceptable latency per utterance

        Returns:
            Dict with pipeline recommendation
        """
        # Estimate time per frame (A100 baseline)
        throughput = self.estimate_throughput(batch_size=1, gpu_tflops=312.0)
        time_per_frame_ms = throughput["time_per_frame_ms"]

        # Frames budget for max latency
        max_frames = int(max_latency_ms / time_per_frame_ms)

        # Determine batching strategy
        if num_utterances <= 4:
            batch_size = num_utterances
            strategy = "full_parallel"
        elif num_utterances <= 10:
            batch_size = min(4, num_utterances)
            strategy = "batched_parallel"
        else:
            batch_size = 4
            strategy = "streaming_batches"

        num_batches = math.ceil(num_utterances / batch_size)
        estimated_latency_ms = time_per_frame_ms * 100  # 100 frames typical
        total_time_ms = estimated_latency_ms * num_batches

        return {
            "num_utterances": num_utterances,
            "recommended_batch_size": batch_size,
            "num_batches": num_batches,
            "parallelism_strategy": strategy,
            "max_latency_ms": max_latency_ms,
            "estimated_latency_per_batch_ms": round(estimated_latency_ms, 2),
            "total_estimated_time_ms": round(total_time_ms, 2),
            "max_frames_per_utterance": max_frames,
        }
