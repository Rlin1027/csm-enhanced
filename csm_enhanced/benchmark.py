"""
CSM Enhanced - Benchmark Module

Pure Python benchmarking utilities for CSM model configurations.
No external dependencies - uses only Python stdlib.
"""

import math
from typing import Dict, List, Tuple, Optional, Any


DEFAULT_BACKBONE = {
    "num_layers": 16,
    "num_heads": 32,
    "num_kv_heads": 8,
    "embed_dim": 2048,
    "intermediate_dim": 8192,
    "max_seq_len": 2048
}

DEFAULT_DECODER = {
    "num_layers": 4,
    "num_heads": 8,
    "num_kv_heads": 2,
    "embed_dim": 1024,
    "intermediate_dim": 8192,
    "max_seq_len": 2048
}


class ModelBenchmark:
    """Benchmark model configurations."""

    def __init__(
        self,
        backbone_config: Optional[Dict] = None,
        decoder_config: Optional[Dict] = None,
        audio_vocab_size: int = 2051,
        num_codebooks: int = 32
    ):
        self.backbone_config = backbone_config or DEFAULT_BACKBONE.copy()
        self.decoder_config = decoder_config or DEFAULT_DECODER.copy()
        self.audio_vocab_size = audio_vocab_size
        self.num_codebooks = num_codebooks
        self.text_vocab_size = 128256

    def _count_transformer_params(self, config: Dict) -> int:
        """Count parameters in a transformer configuration."""
        num_layers = config["num_layers"]
        embed_dim = config["embed_dim"]
        intermediate_dim = config["intermediate_dim"]
        num_heads = config["num_heads"]
        num_kv_heads = config["num_kv_heads"]

        # Per layer parameters
        # Self-attention: Q, K, V projections + output projection
        attn_params = (
            embed_dim * embed_dim +  # Q projection
            embed_dim * (embed_dim // num_heads * num_kv_heads) +  # K projection
            embed_dim * (embed_dim // num_heads * num_kv_heads) +  # V projection
            embed_dim * embed_dim  # Output projection
        )

        # Feed-forward: gate, up, down projections
        ffn_params = (
            embed_dim * intermediate_dim +  # gate
            embed_dim * intermediate_dim +  # up
            intermediate_dim * embed_dim    # down
        )

        # Layer norms (2 per layer, each has 2*embed_dim for scale and shift)
        ln_params = 2 * embed_dim * 2

        per_layer_params = attn_params + ffn_params + ln_params
        total_params = num_layers * per_layer_params

        # Final layer norm
        total_params += 2 * embed_dim

        return total_params

    def benchmark_config(self) -> Dict[str, Any]:
        """Benchmark model configuration and return parameter counts."""
        # Backbone parameters
        backbone_params = self._count_transformer_params(self.backbone_config)

        # Decoder parameters
        decoder_params = self._count_transformer_params(self.decoder_config)

        # Embedding parameters
        text_embedding_params = self.text_vocab_size * self.backbone_config["embed_dim"]
        audio_embedding_params = (self.audio_vocab_size * self.num_codebooks *
                                 self.backbone_config["embed_dim"])

        # Projection layer (backbone_embed -> decoder_embed, no bias)
        projection_params = (self.backbone_config["embed_dim"] *
                            self.decoder_config["embed_dim"])

        # Output heads
        codebook0_head_params = self.backbone_config["embed_dim"] * self.audio_vocab_size
        audio_head_params = ((self.num_codebooks - 1) *
                            self.decoder_config["embed_dim"] *
                            self.audio_vocab_size)

        embedding_params = (text_embedding_params + audio_embedding_params +
                           projection_params + codebook0_head_params +
                           audio_head_params)

        total_params = backbone_params + decoder_params + embedding_params

        # Model size in MB at fp16 (2 bytes per parameter)
        model_size_mb = (total_params * 2) / (1024 * 1024)

        return {
            "total_params": total_params,
            "backbone_params": backbone_params,
            "decoder_params": decoder_params,
            "embedding_params": embedding_params,
            "model_size_mb": model_size_mb
        }

    def compare_configs(self, configs: List[Tuple[str, Dict, Dict]]) -> List[Dict[str, Any]]:
        """Compare multiple backbone/decoder configurations."""
        results = []

        for name, backbone_cfg, decoder_cfg in configs:
            benchmark = ModelBenchmark(
                backbone_config=backbone_cfg,
                decoder_config=decoder_cfg,
                audio_vocab_size=self.audio_vocab_size,
                num_codebooks=self.num_codebooks
            )
            config_result = benchmark.benchmark_config()
            config_result["name"] = name
            results.append(config_result)

        return results

    def estimate_model_quality(self) -> Dict[str, Any]:
        """Estimate model quality metrics based on configuration."""
        backbone_params = self._count_transformer_params(self.backbone_config)
        decoder_params = self._count_transformer_params(self.decoder_config)

        # Quality score based on parameter count and architecture
        # Higher parameters generally mean higher quality
        total_params = backbone_params + decoder_params

        # Base quality score (0-100)
        # Use log scale for parameter count
        param_score = min(100, (math.log10(total_params) - 7) * 50)

        # Adjustment for backbone/decoder ratio
        # Ideal ratio is roughly 5:1 to 20:1
        ratio = backbone_params / max(decoder_params, 1)
        ratio_score = 100 if 5 <= ratio <= 20 else 50 if 2 <= ratio <= 30 else 25

        # Adjustment for number of codebooks (more = better quality)
        codebook_score = min(100, (self.num_codebooks / 32) * 100)

        quality_score = (param_score * 0.5 + ratio_score * 0.3 + codebook_score * 0.2)

        # Capacity rating
        if quality_score >= 80:
            capacity_rating = "excellent"
        elif quality_score >= 60:
            capacity_rating = "good"
        elif quality_score >= 40:
            capacity_rating = "fair"
        else:
            capacity_rating = "limited"

        # Bottleneck analysis
        bottlenecks = []
        if decoder_params < backbone_params / 30:
            bottlenecks.append("decoder_too_small")
        if self.num_codebooks < 16:
            bottlenecks.append("insufficient_codebooks")
        if self.backbone_config["embed_dim"] < 1024:
            bottlenecks.append("low_embedding_dimension")

        bottleneck_analysis = bottlenecks if bottlenecks else ["none"]

        return {
            "quality_score": round(quality_score, 2),
            "capacity_rating": capacity_rating,
            "bottleneck_analysis": bottleneck_analysis
        }

    def generate_model_card(self) -> Dict[str, Any]:
        """Generate a model card with architecture summary."""
        config_info = self.benchmark_config()
        quality_info = self.estimate_model_quality()

        architecture_summary = {
            "backbone": {
                "layers": self.backbone_config["num_layers"],
                "embed_dim": self.backbone_config["embed_dim"],
                "heads": self.backbone_config["num_heads"],
                "params_millions": round(config_info["backbone_params"] / 1e6, 2)
            },
            "decoder": {
                "layers": self.decoder_config["num_layers"],
                "embed_dim": self.decoder_config["embed_dim"],
                "heads": self.decoder_config["num_heads"],
                "params_millions": round(config_info["decoder_params"] / 1e6, 2)
            },
            "audio": {
                "codebooks": self.num_codebooks,
                "vocab_size": self.audio_vocab_size
            }
        }

        capabilities = [
            "text_to_speech",
            "autoregressive_generation",
            f"quality_{quality_info['capacity_rating']}"
        ]

        limitations = []
        if quality_info["quality_score"] < 60:
            limitations.append("limited_model_capacity")
        if self.num_codebooks < 32:
            limitations.append("reduced_audio_fidelity")
        if config_info["model_size_mb"] > 10000:
            limitations.append("large_memory_footprint")

        return {
            "architecture_summary": architecture_summary,
            "capabilities": capabilities,
            "limitations": limitations if limitations else ["none"]
        }


class InferenceBenchmark:
    """Benchmark inference performance."""

    def __init__(
        self,
        backbone_config: Optional[Dict] = None,
        decoder_config: Optional[Dict] = None,
        audio_vocab_size: int = 2051,
        num_codebooks: int = 32
    ):
        self.backbone_config = backbone_config or DEFAULT_BACKBONE.copy()
        self.decoder_config = decoder_config or DEFAULT_DECODER.copy()
        self.audio_vocab_size = audio_vocab_size
        self.num_codebooks = num_codebooks
        self.frame_rate_fps = 12.5  # 80ms per frame = 12.5 fps

    def _estimate_flops_per_token(self, config: Dict) -> int:
        """Estimate FLOPs per token for transformer inference."""
        embed_dim = config["embed_dim"]
        intermediate_dim = config["intermediate_dim"]
        num_layers = config["num_layers"]

        # Approximate FLOPs per layer per token
        # Attention: 2 * seq_len * embed_dim^2 (simplified, assumes seq_len ≈ embed_dim)
        attn_flops = 4 * embed_dim * embed_dim

        # FFN: 2 * (embed_dim * intermediate_dim + intermediate_dim * embed_dim)
        ffn_flops = 4 * embed_dim * intermediate_dim

        per_layer_flops = attn_flops + ffn_flops
        total_flops = num_layers * per_layer_flops

        return total_flops

    def benchmark_generation_speed(
        self,
        text_length: int = 50,
        gpu_tflops: float = 312.0
    ) -> Dict[str, Any]:
        """Benchmark generation speed metrics."""
        # Prefill phase: process text tokens through backbone
        backbone_flops_per_token = self._estimate_flops_per_token(self.backbone_config)
        prefill_flops = text_length * backbone_flops_per_token
        prefill_ms = (prefill_flops / (gpu_tflops * 1e12)) * 1000

        # Decode phase: generate audio frames
        # Each frame requires: 1 backbone forward + (num_codebooks-1) decoder forwards
        decoder_flops_per_token = self._estimate_flops_per_token(self.decoder_config)

        # Per frame: backbone generates codebook0, then decoder generates codebooks 1-31
        per_frame_flops = (backbone_flops_per_token +
                          (self.num_codebooks - 1) * decoder_flops_per_token)
        per_frame_ms = (per_frame_flops / (gpu_tflops * 1e12)) * 1000

        # Total time to generate 1 second of audio (12.5 frames at 80ms per frame)
        frames_per_second = self.frame_rate_fps
        total_ms_per_second_audio = prefill_ms + (per_frame_ms * frames_per_second)

        # Realtime factor (< 1.0 means faster than realtime)
        realtime_factor = total_ms_per_second_audio / 1000.0

        return {
            "prefill_ms": round(prefill_ms, 4),
            "per_frame_ms": round(per_frame_ms, 4),
            "total_ms_per_second_audio": round(total_ms_per_second_audio, 4),
            "realtime_factor": round(realtime_factor, 6)
        }

    def benchmark_latency_breakdown(self) -> Dict[str, Any]:
        """Breakdown of latency across pipeline stages."""
        backbone_flops = self._estimate_flops_per_token(self.backbone_config)
        decoder_flops = self._estimate_flops_per_token(self.decoder_config)

        # Per frame computation
        total_flops = backbone_flops + (self.num_codebooks - 1) * decoder_flops

        backbone_pct = (backbone_flops / total_flops) * 100
        decoder_pct = ((self.num_codebooks - 1) * decoder_flops / total_flops) * 100

        # Sampling and overhead (estimated at ~5% of total)
        sampling_overhead_pct = 3.0
        overhead_pct = 2.0

        # Adjust to normalize to 100%
        compute_total = backbone_pct + decoder_pct
        norm_factor = (100 - sampling_overhead_pct - overhead_pct) / compute_total

        return {
            "backbone_latency_pct": round(backbone_pct * norm_factor, 2),
            "decoder_latency_pct": round(decoder_pct * norm_factor, 2),
            "sampling_latency_pct": sampling_overhead_pct,
            "overhead_pct": overhead_pct
        }

    def benchmark_throughput(
        self,
        batch_sizes: List[int] = None
    ) -> List[Dict[str, Any]]:
        """Benchmark throughput at different batch sizes."""
        if batch_sizes is None:
            batch_sizes = [1, 2, 4, 8]

        results = []
        base_speed = self.benchmark_generation_speed()
        base_per_frame_ms = base_speed["per_frame_ms"]

        for batch_size in batch_sizes:
            # Batching efficiency (simplified model)
            # Larger batches have better GPU utilization but diminishing returns
            efficiency = 1.0 + math.log2(batch_size) * 0.3

            per_frame_ms_batched = base_per_frame_ms / efficiency

            # Avoid division by zero - add small epsilon if needed
            if per_frame_ms_batched == 0:
                per_frame_ms_batched = 0.0001

            frames_per_second = self.frame_rate_fps * batch_size / (per_frame_ms_batched / 1000)

            # Audio seconds per second = frames / frame_rate
            audio_seconds_per_second = frames_per_second / self.frame_rate_fps

            results.append({
                "batch_size": batch_size,
                "frames_per_second": round(frames_per_second, 2),
                "audio_seconds_per_second": round(audio_seconds_per_second, 2)
            })

        return results

    def benchmark_memory_bandwidth(
        self,
        gpu_memory_bandwidth_gbps: float = 2000.0
    ) -> Dict[str, Any]:
        """Analyze compute vs memory bandwidth bottlenecks."""
        # Model size estimation
        model_benchmark = ModelBenchmark(
            self.backbone_config,
            self.decoder_config,
            self.audio_vocab_size,
            self.num_codebooks
        )
        config = model_benchmark.benchmark_config()
        model_size_bytes = config["total_params"] * 2  # fp16

        # Memory bandwidth required per frame
        # Need to load model weights for each forward pass
        memory_bytes_per_frame = model_size_bytes

        # Time to load weights from memory
        memory_time_ms = (memory_bytes_per_frame / (gpu_memory_bandwidth_gbps * 1e9)) * 1000

        # Compute time per frame
        speed = self.benchmark_generation_speed()
        compute_time_ms = speed["per_frame_ms"]

        # Determine bottleneck
        if compute_time_ms > memory_time_ms * 1.5:
            bottleneck = "compute_bound"
            compute_bound = True
            memory_bound = False
        elif memory_time_ms > compute_time_ms * 1.5:
            bottleneck = "memory_bound"
            compute_bound = False
            memory_bound = True
        else:
            bottleneck = "balanced"
            compute_bound = True
            memory_bound = True

        return {
            "compute_bound": compute_bound,
            "memory_bound": memory_bound,
            "bottleneck": bottleneck
        }


class QualityBenchmark:
    """Benchmark quality metrics."""

    def __init__(
        self,
        audio_vocab_size: int = 2051,
        num_codebooks: int = 32,
        sample_rate: int = 24000,
        frame_rate_ms: int = 80
    ):
        self.audio_vocab_size = audio_vocab_size
        self.num_codebooks = num_codebooks
        self.sample_rate = sample_rate
        self.frame_rate_ms = frame_rate_ms
        self.frame_rate_fps = 1000.0 / frame_rate_ms

    def estimate_audio_quality(self) -> Dict[str, Any]:
        """Estimate audio quality based on codec parameters."""
        # Bits per codebook
        bits_per_codebook = math.log2(self.audio_vocab_size)

        # Total bits per frame
        bits_per_frame = bits_per_codebook * self.num_codebooks

        # Bitrate in kbps
        frames_per_second = self.frame_rate_fps
        bitrate_kbps = (bits_per_frame * frames_per_second) / 1000.0

        # Theoretical quality score (0-100)
        # Based on bitrate and number of codebooks
        # High bitrate (>100 kbps) and many codebooks (>24) = high quality
        bitrate_score = min(100, (bitrate_kbps / 150.0) * 100)
        codebook_score = min(100, (self.num_codebooks / 32.0) * 100)

        theoretical_quality_score = (bitrate_score * 0.6 + codebook_score * 0.4)

        # Compression ratio vs raw PCM (16-bit, 24kHz)
        raw_bitrate_kbps = (self.sample_rate * 16) / 1000.0
        compression_ratio = raw_bitrate_kbps / bitrate_kbps

        return {
            "bitrate_kbps": round(bitrate_kbps, 2),
            "theoretical_quality_score": round(theoretical_quality_score, 2),
            "compression_ratio": round(compression_ratio, 2)
        }

    def analyze_codebook_capacity(self) -> Dict[str, Any]:
        """Analyze codebook information capacity."""
        bits_per_codebook = math.log2(self.audio_vocab_size)
        bits_per_frame = bits_per_codebook * self.num_codebooks

        # Information density (bits per millisecond)
        information_density = bits_per_frame / self.frame_rate_ms

        # Capacity utilization (how much of the theoretical capacity is used)
        # Assuming optimal would be ~200 kbps for high-quality speech
        optimal_bitrate_kbps = 200.0
        frames_per_second = self.frame_rate_fps
        actual_bitrate_kbps = (bits_per_frame * frames_per_second) / 1000.0
        capacity_utilization = min(100, (actual_bitrate_kbps / optimal_bitrate_kbps) * 100)

        return {
            "bits_per_frame": round(bits_per_frame, 2),
            "information_density": round(information_density, 4),
            "capacity_utilization": round(capacity_utilization, 2)
        }

    def benchmark_generation_diversity(
        self,
        temperatures: List[float] = None
    ) -> List[Dict[str, Any]]:
        """Benchmark generation diversity at different temperatures."""
        if temperatures is None:
            temperatures = [0.5, 0.7, 0.9, 1.0]

        results = []

        for temp in temperatures:
            # Diversity score increases with temperature
            # But quality may degrade at very high temps
            diversity_score = min(100, temp * 85)

            # Quality tradeoff: optimal at temp ~0.7-0.9
            if 0.7 <= temp <= 0.9:
                quality_tradeoff = "optimal"
            elif temp < 0.7:
                quality_tradeoff = "conservative"
            else:
                quality_tradeoff = "risky"

            results.append({
                "temperature": temp,
                "diversity_score": round(diversity_score, 2),
                "quality_tradeoff": quality_tradeoff
            })

        return results

    def estimate_naturalness_factors(self) -> Dict[str, Any]:
        """Analyze factors affecting speech naturalness."""
        # Codebook contribution
        codebook_factor = min(100, (self.num_codebooks / 32.0) * 100)

        # Sample rate contribution
        sample_rate_factor = min(100, (self.sample_rate / 24000.0) * 100)

        # Frame rate contribution (higher frame rate = smoother)
        ideal_frame_rate_fps = 15.0
        frame_rate_factor = min(100, (self.frame_rate_fps / ideal_frame_rate_fps) * 100)

        # Overall naturalness estimate
        naturalness_score = (
            codebook_factor * 0.4 +
            sample_rate_factor * 0.3 +
            frame_rate_factor * 0.3
        )

        factors = {
            "codebook_contribution": round(codebook_factor, 2),
            "sample_rate_contribution": round(sample_rate_factor, 2),
            "frame_rate_contribution": round(frame_rate_factor, 2),
            "overall_naturalness_score": round(naturalness_score, 2)
        }

        # Identify limiting factors
        limiting_factors = []
        if codebook_factor < 80:
            limiting_factors.append("insufficient_codebooks")
        if sample_rate_factor < 80:
            limiting_factors.append("low_sample_rate")
        if frame_rate_factor < 80:
            limiting_factors.append("low_frame_rate")

        factors["limiting_factors"] = limiting_factors if limiting_factors else ["none"]

        return factors


class ScalingBenchmark:
    """Benchmark scaling behavior."""

    def __init__(
        self,
        backbone_config: Optional[Dict] = None,
        decoder_config: Optional[Dict] = None,
        audio_vocab_size: int = 2051,
        num_codebooks: int = 32
    ):
        self.backbone_config = backbone_config or DEFAULT_BACKBONE.copy()
        self.decoder_config = decoder_config or DEFAULT_DECODER.copy()
        self.audio_vocab_size = audio_vocab_size
        self.num_codebooks = num_codebooks

    def benchmark_context_scaling(
        self,
        context_lengths: List[int] = None
    ) -> List[Dict[str, Any]]:
        """Benchmark scaling with different context lengths."""
        if context_lengths is None:
            context_lengths = [100, 500, 1000, 1500, 2000]

        results = []

        for ctx_len in context_lengths:
            # KV cache memory: 2 * num_layers * (K + V) * ctx_len
            # K, V each have size: ctx_len * (embed_dim / num_heads) * num_kv_heads
            num_layers = self.backbone_config["num_layers"]
            embed_dim = self.backbone_config["embed_dim"]
            num_kv_heads = self.backbone_config["num_kv_heads"]

            kv_size_per_layer = 2 * ctx_len * (embed_dim // self.backbone_config["num_heads"]) * num_kv_heads
            total_kv_bytes = num_layers * kv_size_per_layer * 2  # fp16
            memory_mb = total_kv_bytes / (1024 * 1024)

            # Latency scales roughly with O(ctx_len) for attention
            base_latency = 1.0
            latency_factor = ctx_len / context_lengths[0] if context_lengths else ctx_len / 100

            results.append({
                "context_len": ctx_len,
                "memory_mb": round(memory_mb, 2),
                "latency_factor": round(latency_factor, 2)
            })

        return results

    def benchmark_codebook_scaling(
        self,
        codebook_counts: List[int] = None
    ) -> List[Dict[str, Any]]:
        """Benchmark scaling with different numbers of codebooks."""
        if codebook_counts is None:
            codebook_counts = [8, 16, 32, 64]

        results = []

        for num_cb in codebook_counts:
            # Decoder parameters scale with output heads
            benchmark = ModelBenchmark(
                self.backbone_config,
                self.decoder_config,
                self.audio_vocab_size,
                num_cb
            )
            config = benchmark.benchmark_config()

            # Quality estimate based on codebook count
            quality_estimate = min(100, (num_cb / 32.0) * 100)

            # Decode time scales linearly with codebook count
            decode_time_factor = num_cb / codebook_counts[0] if codebook_counts else num_cb / 8

            results.append({
                "num_codebooks": num_cb,
                "decoder_params": config["decoder_params"],
                "quality_estimate": round(quality_estimate, 2),
                "decode_time_factor": round(decode_time_factor, 2)
            })

        return results

    def benchmark_model_scaling(
        self,
        scale_factors: List[float] = None
    ) -> List[Dict[str, Any]]:
        """Benchmark scaling backbone parameters by different factors."""
        if scale_factors is None:
            scale_factors = [0.25, 0.5, 1.0, 2.0]

        results = []
        base_embed_dim = self.backbone_config["embed_dim"]
        base_intermediate_dim = self.backbone_config["intermediate_dim"]

        for factor in scale_factors:
            # Scale embed_dim and intermediate_dim
            scaled_config = self.backbone_config.copy()
            scaled_config["embed_dim"] = int(base_embed_dim * math.sqrt(factor))
            scaled_config["intermediate_dim"] = int(base_intermediate_dim * math.sqrt(factor))

            # Adjust heads proportionally
            scaled_config["num_heads"] = max(1, int(self.backbone_config["num_heads"] * math.sqrt(factor)))
            scaled_config["num_kv_heads"] = max(1, int(self.backbone_config["num_kv_heads"] * math.sqrt(factor)))

            benchmark = ModelBenchmark(
                scaled_config,
                self.decoder_config,
                self.audio_vocab_size,
                self.num_codebooks
            )
            config = benchmark.benchmark_config()
            quality = benchmark.estimate_model_quality()

            results.append({
                "scale_factor": factor,
                "total_params": config["total_params"],
                "model_size_mb": config["model_size_mb"],
                "quality_score": quality["quality_score"]
            })

        return results

    def estimate_optimal_config(self, target: str = "balanced") -> Dict[str, Any]:
        """Estimate optimal configuration for given target."""
        if target == "speed":
            # Minimize parameters while maintaining quality
            backbone = {
                "num_layers": 8,
                "num_heads": 16,
                "num_kv_heads": 4,
                "embed_dim": 1024,
                "intermediate_dim": 4096,
                "max_seq_len": 2048
            }
            decoder = {
                "num_layers": 2,
                "num_heads": 4,
                "num_kv_heads": 1,
                "embed_dim": 512,
                "intermediate_dim": 4096,
                "max_seq_len": 2048
            }
            num_codebooks = 16

        elif target == "quality":
            # Maximize parameters for best quality
            backbone = {
                "num_layers": 24,
                "num_heads": 48,
                "num_kv_heads": 12,
                "embed_dim": 3072,
                "intermediate_dim": 12288,
                "max_seq_len": 2048
            }
            decoder = {
                "num_layers": 6,
                "num_heads": 12,
                "num_kv_heads": 3,
                "embed_dim": 1536,
                "intermediate_dim": 12288,
                "max_seq_len": 2048
            }
            num_codebooks = 64

        elif target == "memory":
            # Minimize memory footprint
            backbone = {
                "num_layers": 6,
                "num_heads": 12,
                "num_kv_heads": 3,
                "embed_dim": 768,
                "intermediate_dim": 3072,
                "max_seq_len": 2048
            }
            decoder = {
                "num_layers": 2,
                "num_heads": 4,
                "num_kv_heads": 1,
                "embed_dim": 384,
                "intermediate_dim": 3072,
                "max_seq_len": 2048
            }
            num_codebooks = 8

        else:  # balanced
            # Default configuration
            backbone = DEFAULT_BACKBONE.copy()
            decoder = DEFAULT_DECODER.copy()
            num_codebooks = 32

        return {
            "target": target,
            "backbone_config": backbone,
            "decoder_config": decoder,
            "num_codebooks": num_codebooks
        }


class BenchmarkReporter:
    """Generate comprehensive benchmark reports."""

    def __init__(
        self,
        backbone_config: Optional[Dict] = None,
        decoder_config: Optional[Dict] = None,
        audio_vocab_size: int = 2051,
        num_codebooks: int = 32
    ):
        self.backbone_config = backbone_config or DEFAULT_BACKBONE.copy()
        self.decoder_config = decoder_config or DEFAULT_DECODER.copy()
        self.audio_vocab_size = audio_vocab_size
        self.num_codebooks = num_codebooks

    def run_full_benchmark(self, gpu_tflops: float = 312.0) -> Dict[str, Any]:
        """Run comprehensive benchmark suite."""
        model_bench = ModelBenchmark(
            self.backbone_config,
            self.decoder_config,
            self.audio_vocab_size,
            self.num_codebooks
        )

        inference_bench = InferenceBenchmark(
            self.backbone_config,
            self.decoder_config,
            self.audio_vocab_size,
            self.num_codebooks
        )

        quality_bench = QualityBenchmark(
            self.audio_vocab_size,
            self.num_codebooks
        )

        scaling_bench = ScalingBenchmark(
            self.backbone_config,
            self.decoder_config,
            self.audio_vocab_size,
            self.num_codebooks
        )

        results = {
            "model": {
                "config": model_bench.benchmark_config(),
                "quality": model_bench.estimate_model_quality(),
                "card": model_bench.generate_model_card()
            },
            "inference": {
                "speed": inference_bench.benchmark_generation_speed(gpu_tflops=gpu_tflops),
                "latency_breakdown": inference_bench.benchmark_latency_breakdown(),
                "throughput": inference_bench.benchmark_throughput(),
                "memory_bandwidth": inference_bench.benchmark_memory_bandwidth()
            },
            "quality": {
                "audio": quality_bench.estimate_audio_quality(),
                "codebook_capacity": quality_bench.analyze_codebook_capacity(),
                "diversity": quality_bench.benchmark_generation_diversity(),
                "naturalness": quality_bench.estimate_naturalness_factors()
            },
            "scaling": {
                "context": scaling_bench.benchmark_context_scaling(),
                "codebooks": scaling_bench.benchmark_codebook_scaling(),
                "model_size": scaling_bench.benchmark_model_scaling()
            }
        }

        return results

    def generate_summary(self, results: Dict[str, Any]) -> str:
        """Generate formatted summary string."""
        lines = []
        lines.append("=" * 60)
        lines.append("CSM BENCHMARK SUMMARY")
        lines.append("=" * 60)

        # Model info
        model_config = results["model"]["config"]
        lines.append(f"\nModel Size: {model_config['model_size_mb']:.2f} MB")
        lines.append(f"Total Parameters: {model_config['total_params']:,}")
        lines.append(f"  - Backbone: {model_config['backbone_params']:,}")
        lines.append(f"  - Decoder: {model_config['decoder_params']:,}")

        # Quality
        quality = results["model"]["quality"]
        lines.append(f"\nQuality Score: {quality['quality_score']:.2f}/100")
        lines.append(f"Capacity Rating: {quality['capacity_rating']}")

        # Inference speed
        speed = results["inference"]["speed"]
        lines.append(f"\nInference Performance:")
        lines.append(f"  - Prefill: {speed['prefill_ms']:.2f} ms")
        lines.append(f"  - Per Frame: {speed['per_frame_ms']:.2f} ms")
        lines.append(f"  - Realtime Factor: {speed['realtime_factor']:.3f}x")

        # Audio quality
        audio = results["quality"]["audio"]
        lines.append(f"\nAudio Quality:")
        lines.append(f"  - Bitrate: {audio['bitrate_kbps']:.2f} kbps")
        lines.append(f"  - Quality Score: {audio['theoretical_quality_score']:.2f}/100")
        lines.append(f"  - Compression Ratio: {audio['compression_ratio']:.2f}x")

        lines.append("=" * 60)

        return "\n".join(lines)

    def generate_recommendations(
        self,
        results: Dict[str, Any],
        priority: str = "balanced"
    ) -> List[str]:
        """Generate recommendations based on benchmark results."""
        recommendations = []

        model_quality = results["model"]["quality"]
        speed = results["inference"]["speed"]
        audio = results["quality"]["audio"]

        if priority == "speed":
            if speed["realtime_factor"] > 0.5:
                recommendations.append(
                    "Consider reducing model size or codebooks for faster inference"
                )
            if speed["per_frame_ms"] > 50:
                recommendations.append(
                    "Decoder latency is high - consider reducing decoder layers"
                )

        elif priority == "quality":
            if model_quality["quality_score"] < 70:
                recommendations.append(
                    "Increase backbone size for better quality"
                )
            if audio["theoretical_quality_score"] < 70:
                recommendations.append(
                    "Increase number of codebooks for better audio fidelity"
                )
            if "decoder_too_small" in model_quality["bottleneck_analysis"]:
                recommendations.append(
                    "Decoder capacity is limiting - increase decoder size"
                )

        elif priority == "memory":
            model_size_mb = results["model"]["config"]["model_size_mb"]
            if model_size_mb > 5000:
                recommendations.append(
                    "Model is large - consider reducing embed_dim or layers"
                )

        else:  # balanced
            if speed["realtime_factor"] > 1.0:
                recommendations.append(
                    "Inference is slower than realtime - optimize for speed"
                )
            if model_quality["quality_score"] < 60:
                recommendations.append(
                    "Quality score is low - consider increasing model capacity"
                )
            if audio["bitrate_kbps"] < 80:
                recommendations.append(
                    "Audio bitrate is low - increase codebooks or vocab size"
                )

        if not recommendations:
            recommendations.append("Configuration is well-balanced for the target priority")

        return recommendations

    def export_metrics(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """Export flat dictionary of numeric metrics."""
        metrics = {}

        # Model metrics
        model_config = results["model"]["config"]
        metrics["total_params"] = model_config["total_params"]
        metrics["backbone_params"] = model_config["backbone_params"]
        metrics["decoder_params"] = model_config["decoder_params"]
        metrics["model_size_mb"] = model_config["model_size_mb"]

        # Quality metrics
        quality = results["model"]["quality"]
        metrics["quality_score"] = quality["quality_score"]

        # Inference metrics
        speed = results["inference"]["speed"]
        metrics["prefill_ms"] = speed["prefill_ms"]
        metrics["per_frame_ms"] = speed["per_frame_ms"]
        metrics["realtime_factor"] = speed["realtime_factor"]

        # Latency breakdown
        latency = results["inference"]["latency_breakdown"]
        metrics["backbone_latency_pct"] = latency["backbone_latency_pct"]
        metrics["decoder_latency_pct"] = latency["decoder_latency_pct"]

        # Audio quality
        audio = results["quality"]["audio"]
        metrics["bitrate_kbps"] = audio["bitrate_kbps"]
        metrics["audio_quality_score"] = audio["theoretical_quality_score"]
        metrics["compression_ratio"] = audio["compression_ratio"]

        # Naturalness
        naturalness = results["quality"]["naturalness"]
        metrics["naturalness_score"] = naturalness["overall_naturalness_score"]

        return metrics
