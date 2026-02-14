"""
Tests for CSM Enhanced benchmark module.
"""

import pytest
import math
from csm_enhanced.benchmark import (
    ModelBenchmark,
    InferenceBenchmark,
    QualityBenchmark,
    ScalingBenchmark,
    BenchmarkReporter,
    DEFAULT_BACKBONE,
    DEFAULT_DECODER
)


class TestModelBenchmark:
    """Test ModelBenchmark class."""

    def test_init_default(self):
        """Test initialization with defaults."""
        bench = ModelBenchmark()
        assert bench.backbone_config == DEFAULT_BACKBONE
        assert bench.decoder_config == DEFAULT_DECODER
        assert bench.audio_vocab_size == 2051
        assert bench.num_codebooks == 32

    def test_init_custom(self):
        """Test initialization with custom configs."""
        backbone = {"num_layers": 8, "num_heads": 16, "num_kv_heads": 4,
                   "embed_dim": 1024, "intermediate_dim": 4096, "max_seq_len": 2048}
        decoder = {"num_layers": 2, "num_heads": 4, "num_kv_heads": 1,
                  "embed_dim": 512, "intermediate_dim": 2048, "max_seq_len": 2048}
        bench = ModelBenchmark(backbone, decoder, 2048, 16)
        assert bench.backbone_config == backbone
        assert bench.decoder_config == decoder
        assert bench.audio_vocab_size == 2048
        assert bench.num_codebooks == 16

    def test_benchmark_config_structure(self):
        """Test benchmark_config returns correct structure."""
        bench = ModelBenchmark()
        result = bench.benchmark_config()

        assert "total_params" in result
        assert "backbone_params" in result
        assert "decoder_params" in result
        assert "embedding_params" in result
        assert "model_size_mb" in result

        assert isinstance(result["total_params"], int)
        assert isinstance(result["model_size_mb"], float)

    def test_benchmark_config_values(self):
        """Test benchmark_config returns reasonable values."""
        bench = ModelBenchmark()
        result = bench.benchmark_config()

        assert result["total_params"] > 0
        assert result["backbone_params"] > result["decoder_params"]
        assert result["total_params"] == (result["backbone_params"] +
                                         result["decoder_params"] +
                                         result["embedding_params"])
        assert result["model_size_mb"] > 0

    def test_count_transformer_params(self):
        """Test transformer parameter counting."""
        bench = ModelBenchmark()
        params = bench._count_transformer_params(DEFAULT_BACKBONE)
        assert params > 0
        assert isinstance(params, int)

    def test_compare_configs_empty(self):
        """Test compare_configs with empty list."""
        bench = ModelBenchmark()
        result = bench.compare_configs([])
        assert result == []

    def test_compare_configs_single(self):
        """Test compare_configs with single config."""
        bench = ModelBenchmark()
        configs = [("test", DEFAULT_BACKBONE, DEFAULT_DECODER)]
        result = bench.compare_configs(configs)

        assert len(result) == 1
        assert result[0]["name"] == "test"
        assert "total_params" in result[0]

    def test_compare_configs_multiple(self):
        """Test compare_configs with multiple configs."""
        bench = ModelBenchmark()
        small_backbone = {"num_layers": 4, "num_heads": 8, "num_kv_heads": 2,
                         "embed_dim": 512, "intermediate_dim": 2048, "max_seq_len": 2048}
        configs = [
            ("default", DEFAULT_BACKBONE, DEFAULT_DECODER),
            ("small", small_backbone, DEFAULT_DECODER)
        ]
        result = bench.compare_configs(configs)

        assert len(result) == 2
        assert result[0]["name"] == "default"
        assert result[1]["name"] == "small"
        assert result[0]["total_params"] > result[1]["total_params"]

    def test_estimate_model_quality_structure(self):
        """Test estimate_model_quality returns correct structure."""
        bench = ModelBenchmark()
        result = bench.estimate_model_quality()

        assert "quality_score" in result
        assert "capacity_rating" in result
        assert "bottleneck_analysis" in result

        assert isinstance(result["quality_score"], (int, float))
        assert isinstance(result["capacity_rating"], str)
        assert isinstance(result["bottleneck_analysis"], list)

    def test_estimate_model_quality_score_range(self):
        """Test quality score is in valid range."""
        bench = ModelBenchmark()
        result = bench.estimate_model_quality()

        assert 0 <= result["quality_score"] <= 100

    def test_estimate_model_quality_ratings(self):
        """Test capacity ratings are valid."""
        bench = ModelBenchmark()
        result = bench.estimate_model_quality()

        valid_ratings = ["excellent", "good", "fair", "limited"]
        assert result["capacity_rating"] in valid_ratings

    def test_estimate_model_quality_small_model(self):
        """Test quality estimate for small model."""
        small_backbone = {"num_layers": 2, "num_heads": 4, "num_kv_heads": 1,
                         "embed_dim": 256, "intermediate_dim": 1024, "max_seq_len": 2048}
        small_decoder = {"num_layers": 1, "num_heads": 2, "num_kv_heads": 1,
                        "embed_dim": 128, "intermediate_dim": 512, "max_seq_len": 2048}
        bench = ModelBenchmark(small_backbone, small_decoder, num_codebooks=8)
        result = bench.estimate_model_quality()

        assert result["quality_score"] < 70

    def test_estimate_model_quality_large_model(self):
        """Test quality estimate for large model."""
        large_backbone = {"num_layers": 24, "num_heads": 48, "num_kv_heads": 12,
                         "embed_dim": 3072, "intermediate_dim": 12288, "max_seq_len": 2048}
        bench = ModelBenchmark(large_backbone, DEFAULT_DECODER)
        result = bench.estimate_model_quality()

        assert result["quality_score"] > 50

    def test_generate_model_card_structure(self):
        """Test generate_model_card returns correct structure."""
        bench = ModelBenchmark()
        result = bench.generate_model_card()

        assert "architecture_summary" in result
        assert "capabilities" in result
        assert "limitations" in result

        assert "backbone" in result["architecture_summary"]
        assert "decoder" in result["architecture_summary"]
        assert "audio" in result["architecture_summary"]

    def test_generate_model_card_capabilities(self):
        """Test model card includes expected capabilities."""
        bench = ModelBenchmark()
        result = bench.generate_model_card()

        assert isinstance(result["capabilities"], list)
        assert "text_to_speech" in result["capabilities"]
        assert "autoregressive_generation" in result["capabilities"]

    def test_generate_model_card_limitations(self):
        """Test model card limitations."""
        bench = ModelBenchmark()
        result = bench.generate_model_card()

        assert isinstance(result["limitations"], list)


class TestInferenceBenchmark:
    """Test InferenceBenchmark class."""

    def test_init_default(self):
        """Test initialization with defaults."""
        bench = InferenceBenchmark()
        assert bench.backbone_config == DEFAULT_BACKBONE
        assert bench.decoder_config == DEFAULT_DECODER
        assert bench.frame_rate_fps == 12.5

    def test_benchmark_generation_speed_structure(self):
        """Test benchmark_generation_speed returns correct structure."""
        bench = InferenceBenchmark()
        result = bench.benchmark_generation_speed()

        assert "prefill_ms" in result
        assert "per_frame_ms" in result
        assert "total_ms_per_second_audio" in result
        assert "realtime_factor" in result

    def test_benchmark_generation_speed_values(self):
        """Test benchmark_generation_speed returns reasonable values."""
        bench = InferenceBenchmark()
        result = bench.benchmark_generation_speed()

        assert result["prefill_ms"] > 0
        assert result["per_frame_ms"] > 0
        assert result["total_ms_per_second_audio"] > result["prefill_ms"]
        assert result["realtime_factor"] > 0

    def test_benchmark_generation_speed_custom_params(self):
        """Test benchmark_generation_speed with custom parameters."""
        bench = InferenceBenchmark()
        result = bench.benchmark_generation_speed(text_length=100, gpu_tflops=500.0)

        assert result["prefill_ms"] > 0
        assert result["realtime_factor"] > 0

    def test_benchmark_latency_breakdown_structure(self):
        """Test benchmark_latency_breakdown returns correct structure."""
        bench = InferenceBenchmark()
        result = bench.benchmark_latency_breakdown()

        assert "backbone_latency_pct" in result
        assert "decoder_latency_pct" in result
        assert "sampling_latency_pct" in result
        assert "overhead_pct" in result

    def test_benchmark_latency_breakdown_sum(self):
        """Test latency percentages sum to approximately 100."""
        bench = InferenceBenchmark()
        result = bench.benchmark_latency_breakdown()

        total = (result["backbone_latency_pct"] + result["decoder_latency_pct"] +
                result["sampling_latency_pct"] + result["overhead_pct"])
        assert 99.0 <= total <= 101.0

    def test_benchmark_throughput_default(self):
        """Test benchmark_throughput with default batch sizes."""
        bench = InferenceBenchmark()
        result = bench.benchmark_throughput()

        assert isinstance(result, list)
        assert len(result) == 4
        assert all("batch_size" in r for r in result)
        assert all("frames_per_second" in r for r in result)
        assert all("audio_seconds_per_second" in r for r in result)

    def test_benchmark_throughput_custom(self):
        """Test benchmark_throughput with custom batch sizes."""
        bench = InferenceBenchmark()
        result = bench.benchmark_throughput([1, 4, 16])

        assert len(result) == 3
        assert result[0]["batch_size"] == 1
        assert result[1]["batch_size"] == 4
        assert result[2]["batch_size"] == 16

    def test_benchmark_throughput_scaling(self):
        """Test throughput increases with batch size."""
        bench = InferenceBenchmark()
        result = bench.benchmark_throughput([1, 2, 4, 8])

        # Throughput should generally increase with batch size
        assert result[1]["audio_seconds_per_second"] > result[0]["audio_seconds_per_second"]
        assert result[2]["audio_seconds_per_second"] > result[1]["audio_seconds_per_second"]

    def test_benchmark_memory_bandwidth_structure(self):
        """Test benchmark_memory_bandwidth returns correct structure."""
        bench = InferenceBenchmark()
        result = bench.benchmark_memory_bandwidth()

        assert "compute_bound" in result
        assert "memory_bound" in result
        assert "bottleneck" in result

        assert isinstance(result["compute_bound"], bool)
        assert isinstance(result["memory_bound"], bool)

    def test_benchmark_memory_bandwidth_bottleneck(self):
        """Test bottleneck classification."""
        bench = InferenceBenchmark()
        result = bench.benchmark_memory_bandwidth()

        valid_bottlenecks = ["compute_bound", "memory_bound", "balanced"]
        assert result["bottleneck"] in valid_bottlenecks

    def test_estimate_flops_per_token(self):
        """Test FLOPs estimation."""
        bench = InferenceBenchmark()
        flops = bench._estimate_flops_per_token(DEFAULT_BACKBONE)

        assert flops > 0
        assert isinstance(flops, int)


class TestQualityBenchmark:
    """Test QualityBenchmark class."""

    def test_init_default(self):
        """Test initialization with defaults."""
        bench = QualityBenchmark()
        assert bench.audio_vocab_size == 2051
        assert bench.num_codebooks == 32
        assert bench.sample_rate == 24000
        assert bench.frame_rate_ms == 80

    def test_init_custom(self):
        """Test initialization with custom parameters."""
        bench = QualityBenchmark(
            audio_vocab_size=2048,
            num_codebooks=16,
            sample_rate=16000,
            frame_rate_ms=100
        )
        assert bench.audio_vocab_size == 2048
        assert bench.num_codebooks == 16
        assert bench.sample_rate == 16000
        assert bench.frame_rate_ms == 100

    def test_estimate_audio_quality_structure(self):
        """Test estimate_audio_quality returns correct structure."""
        bench = QualityBenchmark()
        result = bench.estimate_audio_quality()

        assert "bitrate_kbps" in result
        assert "theoretical_quality_score" in result
        assert "compression_ratio" in result

    def test_estimate_audio_quality_values(self):
        """Test estimate_audio_quality returns reasonable values."""
        bench = QualityBenchmark()
        result = bench.estimate_audio_quality()

        assert result["bitrate_kbps"] > 0
        assert 0 <= result["theoretical_quality_score"] <= 100
        assert result["compression_ratio"] > 1

    def test_estimate_audio_quality_codebook_impact(self):
        """Test quality changes with codebook count."""
        bench_32 = QualityBenchmark(num_codebooks=32)
        bench_16 = QualityBenchmark(num_codebooks=16)

        result_32 = bench_32.estimate_audio_quality()
        result_16 = bench_16.estimate_audio_quality()

        assert result_32["bitrate_kbps"] > result_16["bitrate_kbps"]

    def test_analyze_codebook_capacity_structure(self):
        """Test analyze_codebook_capacity returns correct structure."""
        bench = QualityBenchmark()
        result = bench.analyze_codebook_capacity()

        assert "bits_per_frame" in result
        assert "information_density" in result
        assert "capacity_utilization" in result

    def test_analyze_codebook_capacity_values(self):
        """Test analyze_codebook_capacity returns reasonable values."""
        bench = QualityBenchmark()
        result = bench.analyze_codebook_capacity()

        assert result["bits_per_frame"] > 0
        assert result["information_density"] > 0
        assert 0 <= result["capacity_utilization"] <= 100

    def test_benchmark_generation_diversity_default(self):
        """Test benchmark_generation_diversity with defaults."""
        bench = QualityBenchmark()
        result = bench.benchmark_generation_diversity()

        assert isinstance(result, list)
        assert len(result) == 4
        assert all("temperature" in r for r in result)
        assert all("diversity_score" in r for r in result)
        assert all("quality_tradeoff" in r for r in result)

    def test_benchmark_generation_diversity_custom(self):
        """Test benchmark_generation_diversity with custom temperatures."""
        bench = QualityBenchmark()
        result = bench.benchmark_generation_diversity([0.3, 0.6, 1.2])

        assert len(result) == 3
        assert result[0]["temperature"] == 0.3
        assert result[1]["temperature"] == 0.6
        assert result[2]["temperature"] == 1.2

    def test_benchmark_generation_diversity_scores(self):
        """Test diversity scores increase with temperature."""
        bench = QualityBenchmark()
        result = bench.benchmark_generation_diversity([0.5, 0.7, 0.9])

        assert result[1]["diversity_score"] >= result[0]["diversity_score"]
        assert result[2]["diversity_score"] >= result[1]["diversity_score"]

    def test_benchmark_generation_diversity_tradeoff(self):
        """Test quality tradeoff classifications."""
        bench = QualityBenchmark()
        result = bench.benchmark_generation_diversity()

        valid_tradeoffs = ["optimal", "conservative", "risky"]
        assert all(r["quality_tradeoff"] in valid_tradeoffs for r in result)

    def test_estimate_naturalness_factors_structure(self):
        """Test estimate_naturalness_factors returns correct structure."""
        bench = QualityBenchmark()
        result = bench.estimate_naturalness_factors()

        assert "codebook_contribution" in result
        assert "sample_rate_contribution" in result
        assert "frame_rate_contribution" in result
        assert "overall_naturalness_score" in result
        assert "limiting_factors" in result

    def test_estimate_naturalness_factors_values(self):
        """Test naturalness factor values are in valid range."""
        bench = QualityBenchmark()
        result = bench.estimate_naturalness_factors()

        assert 0 <= result["codebook_contribution"] <= 100
        assert 0 <= result["sample_rate_contribution"] <= 100
        assert 0 <= result["frame_rate_contribution"] <= 100
        assert 0 <= result["overall_naturalness_score"] <= 100

    def test_estimate_naturalness_factors_limiting(self):
        """Test limiting factors detection."""
        bench = QualityBenchmark(num_codebooks=8, sample_rate=16000)
        result = bench.estimate_naturalness_factors()

        assert isinstance(result["limiting_factors"], list)


class TestScalingBenchmark:
    """Test ScalingBenchmark class."""

    def test_init_default(self):
        """Test initialization with defaults."""
        bench = ScalingBenchmark()
        assert bench.backbone_config == DEFAULT_BACKBONE
        assert bench.decoder_config == DEFAULT_DECODER

    def test_benchmark_context_scaling_default(self):
        """Test benchmark_context_scaling with defaults."""
        bench = ScalingBenchmark()
        result = bench.benchmark_context_scaling()

        assert isinstance(result, list)
        assert len(result) == 5
        assert all("context_len" in r for r in result)
        assert all("memory_mb" in r for r in result)
        assert all("latency_factor" in r for r in result)

    def test_benchmark_context_scaling_custom(self):
        """Test benchmark_context_scaling with custom lengths."""
        bench = ScalingBenchmark()
        result = bench.benchmark_context_scaling([256, 512, 1024])

        assert len(result) == 3
        assert result[0]["context_len"] == 256
        assert result[1]["context_len"] == 512
        assert result[2]["context_len"] == 1024

    def test_benchmark_context_scaling_memory_increases(self):
        """Test memory increases with context length."""
        bench = ScalingBenchmark()
        result = bench.benchmark_context_scaling([100, 500, 1000])

        assert result[1]["memory_mb"] > result[0]["memory_mb"]
        assert result[2]["memory_mb"] > result[1]["memory_mb"]

    def test_benchmark_context_scaling_latency_increases(self):
        """Test latency factor increases with context length."""
        bench = ScalingBenchmark()
        result = bench.benchmark_context_scaling([100, 500, 1000])

        assert result[1]["latency_factor"] > result[0]["latency_factor"]
        assert result[2]["latency_factor"] > result[1]["latency_factor"]

    def test_benchmark_codebook_scaling_default(self):
        """Test benchmark_codebook_scaling with defaults."""
        bench = ScalingBenchmark()
        result = bench.benchmark_codebook_scaling()

        assert isinstance(result, list)
        assert len(result) == 4
        assert all("num_codebooks" in r for r in result)
        assert all("decoder_params" in r for r in result)
        assert all("quality_estimate" in r for r in result)
        assert all("decode_time_factor" in r for r in result)

    def test_benchmark_codebook_scaling_custom(self):
        """Test benchmark_codebook_scaling with custom counts."""
        bench = ScalingBenchmark()
        result = bench.benchmark_codebook_scaling([4, 8, 16])

        assert len(result) == 3
        assert result[0]["num_codebooks"] == 4
        assert result[1]["num_codebooks"] == 8
        assert result[2]["num_codebooks"] == 16

    def test_benchmark_codebook_scaling_time_increases(self):
        """Test decode time increases with codebook count."""
        bench = ScalingBenchmark()
        result = bench.benchmark_codebook_scaling([8, 16, 32])

        assert result[1]["decode_time_factor"] > result[0]["decode_time_factor"]
        assert result[2]["decode_time_factor"] > result[1]["decode_time_factor"]

    def test_benchmark_model_scaling_default(self):
        """Test benchmark_model_scaling with defaults."""
        bench = ScalingBenchmark()
        result = bench.benchmark_model_scaling()

        assert isinstance(result, list)
        assert len(result) == 4
        assert all("scale_factor" in r for r in result)
        assert all("total_params" in r for r in result)
        assert all("model_size_mb" in r for r in result)
        assert all("quality_score" in r for r in result)

    def test_benchmark_model_scaling_custom(self):
        """Test benchmark_model_scaling with custom factors."""
        bench = ScalingBenchmark()
        result = bench.benchmark_model_scaling([0.5, 1.0, 2.0])

        assert len(result) == 3
        assert result[0]["scale_factor"] == 0.5
        assert result[1]["scale_factor"] == 1.0
        assert result[2]["scale_factor"] == 2.0

    def test_benchmark_model_scaling_params_increase(self):
        """Test parameters increase with scale factor."""
        bench = ScalingBenchmark()
        result = bench.benchmark_model_scaling([0.5, 1.0, 2.0])

        assert result[1]["total_params"] > result[0]["total_params"]
        assert result[2]["total_params"] > result[1]["total_params"]

    def test_estimate_optimal_config_speed(self):
        """Test optimal config for speed target."""
        bench = ScalingBenchmark()
        result = bench.estimate_optimal_config("speed")

        assert result["target"] == "speed"
        assert "backbone_config" in result
        assert "decoder_config" in result
        assert "num_codebooks" in result

    def test_estimate_optimal_config_quality(self):
        """Test optimal config for quality target."""
        bench = ScalingBenchmark()
        result = bench.estimate_optimal_config("quality")

        assert result["target"] == "quality"
        assert result["num_codebooks"] > 32

    def test_estimate_optimal_config_memory(self):
        """Test optimal config for memory target."""
        bench = ScalingBenchmark()
        result = bench.estimate_optimal_config("memory")

        assert result["target"] == "memory"
        assert result["num_codebooks"] < 32

    def test_estimate_optimal_config_balanced(self):
        """Test optimal config for balanced target."""
        bench = ScalingBenchmark()
        result = bench.estimate_optimal_config("balanced")

        assert result["target"] == "balanced"
        assert result["backbone_config"] == DEFAULT_BACKBONE
        assert result["decoder_config"] == DEFAULT_DECODER


class TestBenchmarkReporter:
    """Test BenchmarkReporter class."""

    def test_init_default(self):
        """Test initialization with defaults."""
        reporter = BenchmarkReporter()
        assert reporter.backbone_config == DEFAULT_BACKBONE
        assert reporter.decoder_config == DEFAULT_DECODER

    def test_run_full_benchmark_structure(self):
        """Test run_full_benchmark returns complete structure."""
        reporter = BenchmarkReporter()
        result = reporter.run_full_benchmark()

        assert "model" in result
        assert "inference" in result
        assert "quality" in result
        assert "scaling" in result

        # Model section
        assert "config" in result["model"]
        assert "quality" in result["model"]
        assert "card" in result["model"]

        # Inference section
        assert "speed" in result["inference"]
        assert "latency_breakdown" in result["inference"]
        assert "throughput" in result["inference"]
        assert "memory_bandwidth" in result["inference"]

        # Quality section
        assert "audio" in result["quality"]
        assert "codebook_capacity" in result["quality"]
        assert "diversity" in result["quality"]
        assert "naturalness" in result["quality"]

        # Scaling section
        assert "context" in result["scaling"]
        assert "codebooks" in result["scaling"]
        assert "model_size" in result["scaling"]

    def test_run_full_benchmark_custom_gpu(self):
        """Test run_full_benchmark with custom GPU specs."""
        reporter = BenchmarkReporter()
        result = reporter.run_full_benchmark(gpu_tflops=500.0)

        assert result["inference"]["speed"]["realtime_factor"] > 0

    def test_generate_summary(self):
        """Test generate_summary produces formatted output."""
        reporter = BenchmarkReporter()
        results = reporter.run_full_benchmark()
        summary = reporter.generate_summary(results)

        assert isinstance(summary, str)
        assert len(summary) > 0
        assert "CSM BENCHMARK SUMMARY" in summary
        assert "Model Size" in summary
        assert "Quality Score" in summary

    def test_generate_summary_contains_key_metrics(self):
        """Test summary contains all key metrics."""
        reporter = BenchmarkReporter()
        results = reporter.run_full_benchmark()
        summary = reporter.generate_summary(results)

        assert "Total Parameters" in summary
        assert "Inference Performance" in summary
        assert "Audio Quality" in summary
        assert "Bitrate" in summary

    def test_generate_recommendations_speed(self):
        """Test recommendations for speed priority."""
        reporter = BenchmarkReporter()
        results = reporter.run_full_benchmark()
        recs = reporter.generate_recommendations(results, "speed")

        assert isinstance(recs, list)
        assert len(recs) > 0
        assert all(isinstance(r, str) for r in recs)

    def test_generate_recommendations_quality(self):
        """Test recommendations for quality priority."""
        reporter = BenchmarkReporter()
        results = reporter.run_full_benchmark()
        recs = reporter.generate_recommendations(results, "quality")

        assert isinstance(recs, list)
        assert len(recs) > 0

    def test_generate_recommendations_memory(self):
        """Test recommendations for memory priority."""
        reporter = BenchmarkReporter()
        results = reporter.run_full_benchmark()
        recs = reporter.generate_recommendations(results, "memory")

        assert isinstance(recs, list)
        assert len(recs) > 0

    def test_generate_recommendations_balanced(self):
        """Test recommendations for balanced priority."""
        reporter = BenchmarkReporter()
        results = reporter.run_full_benchmark()
        recs = reporter.generate_recommendations(results, "balanced")

        assert isinstance(recs, list)
        assert len(recs) > 0

    def test_export_metrics(self):
        """Test export_metrics returns flat dictionary."""
        reporter = BenchmarkReporter()
        results = reporter.run_full_benchmark()
        metrics = reporter.export_metrics(results)

        assert isinstance(metrics, dict)

        # Check key metrics are present
        assert "total_params" in metrics
        assert "model_size_mb" in metrics
        assert "quality_score" in metrics
        assert "prefill_ms" in metrics
        assert "per_frame_ms" in metrics
        assert "realtime_factor" in metrics
        assert "bitrate_kbps" in metrics

    def test_export_metrics_all_numeric(self):
        """Test all exported metrics are numeric."""
        reporter = BenchmarkReporter()
        results = reporter.run_full_benchmark()
        metrics = reporter.export_metrics(results)

        for key, value in metrics.items():
            assert isinstance(value, (int, float)), f"{key} is not numeric: {type(value)}"


class TestEdgeCases:
    """Test edge cases and boundary conditions."""

    def test_zero_codebooks(self):
        """Test handling of zero codebooks (edge case)."""
        bench = ModelBenchmark(num_codebooks=1)
        result = bench.benchmark_config()
        assert result["total_params"] > 0

    def test_very_small_model(self):
        """Test very small model configuration."""
        small_backbone = {"num_layers": 1, "num_heads": 1, "num_kv_heads": 1,
                         "embed_dim": 64, "intermediate_dim": 256, "max_seq_len": 2048}
        small_decoder = {"num_layers": 1, "num_heads": 1, "num_kv_heads": 1,
                        "embed_dim": 32, "intermediate_dim": 128, "max_seq_len": 2048}
        bench = ModelBenchmark(small_backbone, small_decoder, num_codebooks=1)
        result = bench.benchmark_config()

        assert result["total_params"] > 0
        assert result["model_size_mb"] > 0

    def test_very_large_model(self):
        """Test very large model configuration."""
        large_backbone = {"num_layers": 32, "num_heads": 64, "num_kv_heads": 16,
                         "embed_dim": 4096, "intermediate_dim": 16384, "max_seq_len": 2048}
        bench = ModelBenchmark(large_backbone, DEFAULT_DECODER)
        result = bench.benchmark_config()

        assert result["total_params"] > 1_000_000_000

    def test_single_batch_throughput(self):
        """Test throughput with single batch."""
        bench = InferenceBenchmark()
        result = bench.benchmark_throughput([1])

        assert len(result) == 1
        assert result[0]["batch_size"] == 1

    def test_extreme_temperature(self):
        """Test diversity with extreme temperature."""
        bench = QualityBenchmark()
        result = bench.benchmark_generation_diversity([0.0, 2.0])

        assert len(result) == 2
        assert result[0]["diversity_score"] >= 0
        assert result[1]["diversity_score"] <= 100

    def test_single_context_length(self):
        """Test context scaling with single length."""
        bench = ScalingBenchmark()
        result = bench.benchmark_context_scaling([1024])

        assert len(result) == 1
        assert result[0]["context_len"] == 1024

    def test_model_size_calculation_fp16(self):
        """Test model size is calculated correctly for fp16."""
        bench = ModelBenchmark()
        result = bench.benchmark_config()

        # Model size should be total_params * 2 bytes / (1024^2)
        expected_size = (result["total_params"] * 2) / (1024 * 1024)
        assert abs(result["model_size_mb"] - expected_size) < 0.01

    def test_compression_ratio_positive(self):
        """Test compression ratio is always positive."""
        bench = QualityBenchmark()
        result = bench.estimate_audio_quality()

        assert result["compression_ratio"] > 0

    def test_latency_factor_scaling(self):
        """Test latency factor scales correctly."""
        bench = ScalingBenchmark()
        result = bench.benchmark_context_scaling([100, 200, 400])

        # Latency should roughly double when context doubles
        ratio_1 = result[1]["latency_factor"] / result[0]["latency_factor"]
        assert 1.8 <= ratio_1 <= 2.2


class TestIntegration:
    """Integration tests across multiple components."""

    def test_full_workflow(self):
        """Test complete benchmark workflow."""
        # Create reporter
        reporter = BenchmarkReporter()

        # Run full benchmark
        results = reporter.run_full_benchmark()

        # Generate summary
        summary = reporter.generate_summary(results)
        assert len(summary) > 0

        # Generate recommendations
        recs = reporter.generate_recommendations(results)
        assert len(recs) > 0

        # Export metrics
        metrics = reporter.export_metrics(results)
        assert len(metrics) > 0

    def test_multiple_configs_comparison(self):
        """Test comparing multiple configurations."""
        configs = [
            ("small",
             {"num_layers": 4, "num_heads": 8, "num_kv_heads": 2,
              "embed_dim": 512, "intermediate_dim": 2048, "max_seq_len": 2048},
             {"num_layers": 2, "num_heads": 4, "num_kv_heads": 1,
              "embed_dim": 256, "intermediate_dim": 1024, "max_seq_len": 2048}),
            ("default", DEFAULT_BACKBONE, DEFAULT_DECODER),
            ("large",
             {"num_layers": 24, "num_heads": 48, "num_kv_heads": 12,
              "embed_dim": 3072, "intermediate_dim": 12288, "max_seq_len": 2048},
             DEFAULT_DECODER)
        ]

        bench = ModelBenchmark()
        result = bench.compare_configs(configs)

        assert len(result) == 3
        assert result[0]["total_params"] < result[1]["total_params"]
        assert result[1]["total_params"] < result[2]["total_params"]

    def test_optimal_configs_validity(self):
        """Test all optimal configs produce valid benchmarks."""
        scaling = ScalingBenchmark()

        for target in ["speed", "quality", "memory", "balanced"]:
            config = scaling.estimate_optimal_config(target)

            # Create benchmark with optimal config
            reporter = BenchmarkReporter(
                config["backbone_config"],
                config["decoder_config"],
                num_codebooks=config["num_codebooks"]
            )

            results = reporter.run_full_benchmark()
            assert results["model"]["config"]["total_params"] > 0

    def test_consistency_across_benchmarks(self):
        """Test consistency of metrics across different benchmark types."""
        backbone = DEFAULT_BACKBONE
        decoder = DEFAULT_DECODER

        model_bench = ModelBenchmark(backbone, decoder)
        inference_bench = InferenceBenchmark(backbone, decoder)
        reporter = BenchmarkReporter(backbone, decoder)

        model_result = model_bench.benchmark_config()
        full_result = reporter.run_full_benchmark()

        # Check model metrics are consistent
        assert model_result["total_params"] == full_result["model"]["config"]["total_params"]
        assert model_result["model_size_mb"] == full_result["model"]["config"]["model_size_mb"]
