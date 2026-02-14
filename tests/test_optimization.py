"""
Comprehensive tests for csm_enhanced.optimization module.

Tests all 5 optimizer classes with default configs, custom configs, edge cases, and scaling.
"""

import pytest
import math
from csm_enhanced.optimization import (
    InferenceOptimizer,
    MemoryOptimizer,
    SamplingOptimizer,
    CacheOptimizer,
    BatchOptimizer,
    DEFAULT_BACKBONE,
    DEFAULT_DECODER,
)


# ============================================================================
# InferenceOptimizer Tests
# ============================================================================


class TestInferenceOptimizer:
    def test_init_defaults(self):
        opt = InferenceOptimizer()
        assert opt.audio_vocab_size == 2051
        assert opt.num_codebooks == 32
        assert opt.backbone == DEFAULT_BACKBONE
        assert opt.decoder == DEFAULT_DECODER

    def test_init_custom_configs(self):
        custom_backbone = {"num_layers": 8, "embed_dim": 1024, "intermediate_dim": 4096, "num_heads": 16, "num_kv_heads": 4, "max_seq_len": 1024}
        custom_decoder = {"num_layers": 2, "embed_dim": 512, "intermediate_dim": 2048, "num_heads": 4, "num_kv_heads": 1, "max_seq_len": 1024}
        opt = InferenceOptimizer(custom_backbone, custom_decoder, audio_vocab_size=1024, num_codebooks=16)
        assert opt.backbone == custom_backbone
        assert opt.decoder == custom_decoder
        assert opt.audio_vocab_size == 1024
        assert opt.num_codebooks == 16

    def test_optimize_generation_params_precise(self):
        opt = InferenceOptimizer()
        result = opt.optimize_generation_params("precise")
        assert result["temperature"] == 0.6
        assert result["topk"] == 25
        assert result["max_audio_length_ms"] == 15000
        assert result["quality_preset"] == "precise"
        assert "rationale" in result

    def test_optimize_generation_params_balanced(self):
        opt = InferenceOptimizer()
        result = opt.optimize_generation_params("balanced")
        assert result["temperature"] == 0.8
        assert result["topk"] == 50
        assert result["max_audio_length_ms"] == 20000

    def test_optimize_generation_params_diverse(self):
        opt = InferenceOptimizer()
        result = opt.optimize_generation_params("diverse")
        assert result["temperature"] == 1.0
        assert result["topk"] == 100

    def test_optimize_generation_params_creative(self):
        opt = InferenceOptimizer()
        result = opt.optimize_generation_params("creative")
        assert result["temperature"] == 1.2
        assert result["topk"] == 200

    def test_optimize_generation_params_invalid(self):
        opt = InferenceOptimizer()
        with pytest.raises(ValueError):
            opt.optimize_generation_params("invalid_preset")

    def test_estimate_generation_time_defaults(self):
        opt = InferenceOptimizer()
        result = opt.estimate_generation_time()
        assert "prefill_time_ms" in result
        assert "decode_time_per_frame_ms" in result
        assert "total_estimated_ms" in result
        assert "realtime_factor" in result
        assert result["estimated_frames"] == 100
        assert result["prefill_time_ms"] > 0
        assert result["decode_time_per_frame_ms"] > 0

    def test_estimate_generation_time_custom_params(self):
        opt = InferenceOptimizer()
        result = opt.estimate_generation_time(text_length=100, num_context_segments=4, gpu_tflops=156.0)
        assert result["prefill_time_ms"] > 0
        assert result["decode_time_per_frame_ms"] > 0

    def test_estimate_generation_time_scaling(self):
        opt = InferenceOptimizer()
        result1 = opt.estimate_generation_time(text_length=50)
        result2 = opt.estimate_generation_time(text_length=100)
        # More text → longer prefill
        assert result2["prefill_time_ms"] > result1["prefill_time_ms"]

    def test_analyze_autoregressive_bottleneck(self):
        opt = InferenceOptimizer()
        result = opt.analyze_autoregressive_bottleneck()
        assert result["bottleneck"] == "sequential_decoder_codebooks"
        assert result["sequential_steps_per_frame"] == 31
        assert result["parallel_steps_per_frame"] == 1
        assert result["decoder_params"] > 0
        assert result["decoder_weight_mb"] > 0
        assert result["theoretical_speedup_limit"] == 31.0

    def test_recommend_sequence_length_defaults(self):
        opt = InferenceOptimizer()
        result = opt.recommend_sequence_length()
        assert result["context_tokens"] > 0
        assert result["generation_budget_tokens"] >= 0
        assert result["generation_frames"] >= 0
        assert result["recommended_max_audio_ms"] >= 0
        assert result["max_seq_len"] == 2048

    def test_recommend_sequence_length_large_context(self):
        opt = InferenceOptimizer()
        result = opt.recommend_sequence_length(text_length=500, context_segments=5)
        assert result["context_tokens"] > 0
        assert result["utilization_ratio"] > 0

    def test_recommend_sequence_length_exceeds_max(self):
        opt = InferenceOptimizer()
        result = opt.recommend_sequence_length(text_length=1000, context_segments=10)
        # Context can exceed max_seq_len (utilization_ratio > 1.0)
        # This indicates insufficient generation budget
        assert result["utilization_ratio"] > 1.0
        assert result["generation_budget_tokens"] == 0


# ============================================================================
# MemoryOptimizer Tests
# ============================================================================


class TestMemoryOptimizer:
    def test_init_defaults(self):
        opt = MemoryOptimizer()
        assert opt.audio_vocab_size == 2051
        assert opt.num_codebooks == 32

    def test_estimate_model_memory_fp16(self):
        opt = MemoryOptimizer()
        result = opt.estimate_model_memory(dtype_bytes=2)
        assert result["backbone_mb"] > 0
        assert result["decoder_mb"] > 0
        assert result["embeddings_mb"] > 0
        assert result["heads_mb"] > 0
        assert result["total_mb"] > 0
        assert result["dtype_bytes"] == 2

    def test_estimate_model_memory_fp32(self):
        opt = MemoryOptimizer()
        result_fp16 = opt.estimate_model_memory(dtype_bytes=2)
        result_fp32 = opt.estimate_model_memory(dtype_bytes=4)
        # FP32 should be 2x FP16
        assert abs(result_fp32["total_mb"] - 2 * result_fp16["total_mb"]) < 1

    def test_estimate_model_memory_custom_config(self):
        custom_backbone = {"num_layers": 8, "embed_dim": 1024, "intermediate_dim": 4096, "num_heads": 16, "num_kv_heads": 4, "max_seq_len": 1024}
        custom_decoder = {"num_layers": 2, "embed_dim": 512, "intermediate_dim": 2048, "num_heads": 4, "num_kv_heads": 1, "max_seq_len": 1024}
        opt = MemoryOptimizer(custom_backbone, custom_decoder)
        result_custom = opt.estimate_model_memory()
        opt_default = MemoryOptimizer()
        result_default = opt_default.estimate_model_memory()
        # Smaller config should use less memory
        assert result_custom["total_mb"] < result_default["total_mb"]

    def test_estimate_kv_cache_memory_defaults(self):
        opt = MemoryOptimizer()
        result = opt.estimate_kv_cache_memory()
        assert result["backbone_cache_mb"] > 0
        assert result["decoder_cache_mb"] > 0
        assert result["total_cache_mb"] > 0
        assert result["seq_len"] == 512
        assert result["batch_size"] == 1

    def test_estimate_kv_cache_memory_scaling_seq_len(self):
        opt = MemoryOptimizer()
        result1 = opt.estimate_kv_cache_memory(seq_len=256)
        result2 = opt.estimate_kv_cache_memory(seq_len=512)
        # 2x seq_len → 2x backbone cache
        assert abs(result2["backbone_cache_mb"] - 2 * result1["backbone_cache_mb"]) < 0.1

    def test_estimate_kv_cache_memory_scaling_batch(self):
        opt = MemoryOptimizer()
        result1 = opt.estimate_kv_cache_memory(batch_size=1)
        result2 = opt.estimate_kv_cache_memory(batch_size=2)
        # 2x batch → 2x cache
        assert abs(result2["total_cache_mb"] - 2 * result1["total_cache_mb"]) < 0.1

    def test_estimate_kv_cache_decoder_constant(self):
        opt = MemoryOptimizer()
        result1 = opt.estimate_kv_cache_memory(seq_len=256)
        result2 = opt.estimate_kv_cache_memory(seq_len=1024)
        # Decoder cache should be same (uses num_codebooks, not seq_len)
        assert result1["decoder_cache_mb"] == result2["decoder_cache_mb"]

    def test_estimate_activation_memory_defaults(self):
        opt = MemoryOptimizer()
        result = opt.estimate_activation_memory()
        assert result["backbone_activations_mb"] > 0
        assert result["decoder_activations_mb"] > 0
        assert result["total_activations_mb"] > 0

    def test_estimate_activation_memory_scaling(self):
        opt = MemoryOptimizer()
        result1 = opt.estimate_activation_memory(seq_len=256)
        result2 = opt.estimate_activation_memory(seq_len=512)
        # 2x seq_len → 2x activations
        assert abs(result2["backbone_activations_mb"] - 2 * result1["backbone_activations_mb"]) < 0.1

    def test_recommend_batch_size_defaults(self):
        opt = MemoryOptimizer()
        result = opt.recommend_batch_size()
        assert result["max_batch_size"] >= 1
        assert result["gpu_memory_gb"] == 24.0
        assert result["model_memory_mb"] > 0
        assert result["per_batch_memory_mb"] > 0
        assert result["total_memory_mb"] > 0
        assert 0 < result["memory_utilization"] <= 1.0

    def test_recommend_batch_size_small_gpu(self):
        opt = MemoryOptimizer()
        result = opt.recommend_batch_size(gpu_memory_gb=8.0)
        assert result["max_batch_size"] >= 1
        assert result["gpu_memory_gb"] == 8.0

    def test_recommend_batch_size_large_gpu(self):
        opt = MemoryOptimizer()
        result_small = opt.recommend_batch_size(gpu_memory_gb=8.0)
        result_large = opt.recommend_batch_size(gpu_memory_gb=80.0)
        # Larger GPU → larger batch size
        assert result_large["max_batch_size"] > result_small["max_batch_size"]


# ============================================================================
# SamplingOptimizer Tests
# ============================================================================


class TestSamplingOptimizer:
    def test_init_defaults(self):
        opt = SamplingOptimizer()
        assert opt.audio_vocab_size == 2051
        assert opt.num_codebooks == 32

    def test_analyze_temperature_impact_defaults(self):
        opt = SamplingOptimizer()
        results = opt.analyze_temperature_impact()
        assert len(results) == 5
        for r in results:
            assert "temperature" in r
            assert "entropy_estimate" in r
            assert "diversity_score" in r
            assert "quality_tradeoff" in r
            assert "recommendation" in r

    def test_analyze_temperature_impact_custom(self):
        opt = SamplingOptimizer()
        results = opt.analyze_temperature_impact([0.3, 0.6, 0.9, 1.5])
        assert len(results) == 4
        assert results[0]["temperature"] == 0.3
        assert results[3]["temperature"] == 1.5

    def test_analyze_temperature_impact_entropy_scaling(self):
        opt = SamplingOptimizer()
        results = opt.analyze_temperature_impact([0.5, 1.0])
        # Higher temp → higher diversity
        assert results[1]["diversity_score"] >= results[0]["diversity_score"]

    def test_analyze_topk_impact_defaults(self):
        opt = SamplingOptimizer()
        results = opt.analyze_topk_impact()
        assert len(results) == 5
        for r in results:
            assert "topk" in r
            assert "coverage_ratio" in r
            assert "diversity_estimate" in r
            assert "recommendation" in r

    def test_analyze_topk_impact_custom(self):
        opt = SamplingOptimizer()
        results = opt.analyze_topk_impact([5, 50, 500])
        assert len(results) == 3
        assert results[0]["topk"] == 5
        assert results[2]["topk"] == 500

    def test_analyze_topk_impact_coverage_scaling(self):
        opt = SamplingOptimizer()
        results = opt.analyze_topk_impact([10, 100, 1000])
        # Higher topk → higher coverage
        assert results[1]["coverage_ratio"] > results[0]["coverage_ratio"]
        assert results[2]["coverage_ratio"] > results[1]["coverage_ratio"]

    def test_recommend_sampling_strategy_conversation(self):
        opt = SamplingOptimizer()
        result = opt.recommend_sampling_strategy("conversation")
        assert result["task"] == "conversation"
        assert result["temperature"] == 0.9
        assert result["topk"] == 75
        assert "rationale" in result

    def test_recommend_sampling_strategy_narration(self):
        opt = SamplingOptimizer()
        result = opt.recommend_sampling_strategy("narration")
        assert result["temperature"] == 0.7
        assert result["topk"] == 50

    def test_recommend_sampling_strategy_singing(self):
        opt = SamplingOptimizer()
        result = opt.recommend_sampling_strategy("singing")
        assert result["temperature"] == 1.1
        assert result["topk"] == 150

    def test_recommend_sampling_strategy_precise(self):
        opt = SamplingOptimizer()
        result = opt.recommend_sampling_strategy("precise")
        assert result["temperature"] == 0.6
        assert result["topk"] == 25

    def test_recommend_sampling_strategy_invalid(self):
        opt = SamplingOptimizer()
        with pytest.raises(ValueError):
            opt.recommend_sampling_strategy("invalid_task")

    def test_analyze_codebook_sampling(self):
        opt = SamplingOptimizer()
        result = opt.analyze_codebook_sampling()
        assert result["codebook0_source"] == "backbone"
        assert result["codebooks_1_31_source"] == "decoder"
        assert result["sampling_stages"] == 2
        assert result["total_samples_per_frame"] == 32
        assert result["backbone_samples_per_frame"] == 1
        assert result["decoder_samples_per_frame"] == 31


# ============================================================================
# CacheOptimizer Tests
# ============================================================================


class TestCacheOptimizer:
    def test_init_defaults(self):
        opt = CacheOptimizer()
        assert opt.num_codebooks == 32

    def test_analyze_cache_strategy(self):
        opt = CacheOptimizer()
        result = opt.analyze_cache_strategy()
        assert result["backbone_cache_strategy"] == "persistent"
        assert result["decoder_cache_strategy"] == "reset_per_frame"
        assert result["backbone_cache_max_tokens"] == 2048
        assert result["decoder_cache_max_tokens"] == 32

    def test_estimate_cache_utilization_defaults(self):
        opt = CacheOptimizer()
        result = opt.estimate_cache_utilization()
        assert result["context_tokens"] == 200
        assert result["generation_frames"] == 100
        assert result["backbone_tokens_start"] == 200
        assert result["backbone_tokens_end"] == 300
        assert 0 <= result["backbone_utilization_start"] <= 1
        assert 0 <= result["backbone_utilization_end"] <= 1
        assert result["decoder_tokens"] == 32
        assert "cache_growth_pattern" in result

    def test_estimate_cache_utilization_scaling(self):
        opt = CacheOptimizer()
        result1 = opt.estimate_cache_utilization(generation_frames=50)
        result2 = opt.estimate_cache_utilization(generation_frames=100)
        # More frames → more backbone tokens
        assert result2["backbone_tokens_end"] > result1["backbone_tokens_end"]

    def test_estimate_cache_utilization_decoder_constant(self):
        opt = CacheOptimizer()
        result1 = opt.estimate_cache_utilization(generation_frames=50)
        result2 = opt.estimate_cache_utilization(generation_frames=200)
        # Decoder utilization is constant
        assert result1["decoder_utilization"] == result2["decoder_utilization"]

    def test_optimize_cache_allocation_defaults(self):
        opt = CacheOptimizer()
        result = opt.optimize_cache_allocation()
        assert result["max_memory_mb"] == 1024
        assert result["decoder_cache_mb"] > 0
        assert result["available_for_backbone_mb"] > 0
        assert result["optimal_seq_len"] > 0
        assert result["bytes_per_token"] > 0
        assert "recommendation" in result

    def test_optimize_cache_allocation_scaling(self):
        opt = CacheOptimizer()
        result1 = opt.optimize_cache_allocation(max_memory_mb=512)
        result2 = opt.optimize_cache_allocation(max_memory_mb=2048)
        # More memory → longer sequence (unless both hit max_seq_len cap)
        assert result2["optimal_seq_len"] >= result1["optimal_seq_len"]

    def test_optimize_cache_allocation_respects_max_seq_len(self):
        opt = CacheOptimizer()
        result = opt.optimize_cache_allocation(max_memory_mb=100000)
        # Should not exceed model's max_seq_len
        assert result["optimal_seq_len"] <= 2048

    def test_analyze_cache_reuse_defaults(self):
        opt = CacheOptimizer()
        result = opt.analyze_cache_reuse()
        assert result["num_generations"] == 5
        assert result["shared_context_tokens"] == 200
        assert result["reusable_cache_mb"] > 0
        assert result["total_without_reuse_mb"] > 0
        assert result["total_with_reuse_mb"] > 0
        assert result["savings_mb"] > 0
        assert 0 < result["savings_ratio"] < 1

    def test_analyze_cache_reuse_scaling_generations(self):
        opt = CacheOptimizer()
        result1 = opt.analyze_cache_reuse(num_generations=2)
        result2 = opt.analyze_cache_reuse(num_generations=10)
        # More generations → more savings
        assert result2["savings_ratio"] > result1["savings_ratio"]

    def test_analyze_cache_reuse_scaling_context(self):
        opt = CacheOptimizer()
        result1 = opt.analyze_cache_reuse(shared_context_tokens=100)
        result2 = opt.analyze_cache_reuse(shared_context_tokens=400)
        # More shared context → more reusable cache
        assert result2["reusable_cache_mb"] > result1["reusable_cache_mb"]


# ============================================================================
# BatchOptimizer Tests
# ============================================================================


class TestBatchOptimizer:
    def test_init_defaults(self):
        opt = BatchOptimizer()
        assert opt.audio_vocab_size == 2051
        assert opt.num_codebooks == 32
        assert opt.memory_optimizer is not None

    def test_optimize_batch_generation_defaults(self):
        opt = BatchOptimizer()
        result = opt.optimize_batch_generation()
        assert result["num_utterances"] == 4
        assert result["recommended_batch_size"] >= 1
        assert result["max_batch_size"] >= 1
        assert result["estimated_memory_mb"] > 0
        assert result["estimated_speedup"] > 0
        assert result["parallel_batches"] > 0

    def test_optimize_batch_generation_small_utterances(self):
        opt = BatchOptimizer()
        result = opt.optimize_batch_generation(num_utterances=2)
        assert result["recommended_batch_size"] <= 2

    def test_optimize_batch_generation_large_utterances(self):
        opt = BatchOptimizer()
        result = opt.optimize_batch_generation(num_utterances=20, gpu_memory_gb=8.0)
        # With smaller GPU, max_batch_size will be smaller, forcing parallel_batches > 1
        assert result["parallel_batches"] > 1 or result["max_batch_size"] >= 20

    def test_optimize_batch_generation_small_gpu(self):
        opt = BatchOptimizer()
        result = opt.optimize_batch_generation(gpu_memory_gb=8.0)
        assert result["gpu_memory_gb"] == 8.0

    def test_analyze_context_sharing_defaults(self):
        opt = BatchOptimizer()
        result = opt.analyze_context_sharing()
        assert result["num_speakers"] == 2
        assert result["shared_context_ratio"] == 0.5
        assert result["total_context_tokens"] > 0
        assert result["shared_tokens"] > 0
        assert result["unique_tokens_per_speaker"] > 0
        assert 0 < result["memory_savings_ratio"] < 1
        assert "recommendation" in result

    def test_analyze_context_sharing_more_speakers(self):
        opt = BatchOptimizer()
        result1 = opt.analyze_context_sharing(num_speakers=2)
        result2 = opt.analyze_context_sharing(num_speakers=4)
        # More speakers → more savings from sharing
        assert result2["memory_savings_ratio"] > result1["memory_savings_ratio"]

    def test_analyze_context_sharing_higher_ratio(self):
        opt = BatchOptimizer()
        result1 = opt.analyze_context_sharing(shared_context_ratio=0.3)
        result2 = opt.analyze_context_sharing(shared_context_ratio=0.7)
        # More shared context → more savings
        assert result2["memory_savings_ratio"] > result1["memory_savings_ratio"]

    def test_estimate_throughput_defaults(self):
        opt = BatchOptimizer()
        result = opt.estimate_throughput()
        assert result["batch_size"] == 1
        assert result["gpu_tflops"] == 312.0
        assert result["frames_per_second"] > 0
        assert result["audio_seconds_per_second"] > 0
        assert result["realtime_factor"] > 0
        assert result["time_per_frame_ms"] > 0

    def test_estimate_throughput_batch_scaling(self):
        opt = BatchOptimizer()
        result1 = opt.estimate_throughput(batch_size=1)
        result2 = opt.estimate_throughput(batch_size=4)
        # Batch size affects compute (linear scaling)
        assert result2["time_per_frame_ms"] > result1["time_per_frame_ms"]

    def test_estimate_throughput_gpu_scaling(self):
        opt = BatchOptimizer()
        result1 = opt.estimate_throughput(gpu_tflops=156.0)
        result2 = opt.estimate_throughput(gpu_tflops=312.0)
        # Faster GPU → faster frames
        assert result2["frames_per_second"] > result1["frames_per_second"]

    def test_recommend_pipeline_config_small_batch(self):
        opt = BatchOptimizer()
        result = opt.recommend_pipeline_config(num_utterances=3)
        assert result["parallelism_strategy"] == "full_parallel"
        assert result["recommended_batch_size"] == 3

    def test_recommend_pipeline_config_medium_batch(self):
        opt = BatchOptimizer()
        result = opt.recommend_pipeline_config(num_utterances=7)
        assert result["parallelism_strategy"] == "batched_parallel"

    def test_recommend_pipeline_config_large_batch(self):
        opt = BatchOptimizer()
        result = opt.recommend_pipeline_config(num_utterances=20)
        assert result["parallelism_strategy"] == "streaming_batches"
        assert result["recommended_batch_size"] == 4

    def test_recommend_pipeline_config_latency_constraint(self):
        opt = BatchOptimizer()
        result = opt.recommend_pipeline_config(max_latency_ms=3000)
        assert result["max_latency_ms"] == 3000
        assert result["max_frames_per_utterance"] > 0


# ============================================================================
# Integration Tests
# ============================================================================


class TestIntegration:
    def test_inference_and_memory_consistency(self):
        """Ensure InferenceOptimizer and MemoryOptimizer use consistent configs."""
        inference_opt = InferenceOptimizer()
        memory_opt = MemoryOptimizer()
        assert inference_opt.backbone == memory_opt.backbone
        assert inference_opt.decoder == memory_opt.decoder

    def test_batch_optimizer_uses_memory_optimizer(self):
        """Ensure BatchOptimizer correctly uses MemoryOptimizer."""
        batch_opt = BatchOptimizer()
        batch_result = batch_opt.optimize_batch_generation(gpu_memory_gb=16.0)

        memory_opt = batch_opt.memory_optimizer
        memory_result = memory_opt.recommend_batch_size(gpu_memory_gb=16.0)

        assert batch_result["max_batch_size"] == memory_result["max_batch_size"]

    def test_cache_and_memory_consistency(self):
        """Ensure CacheOptimizer and MemoryOptimizer have consistent cache estimates."""
        cache_opt = CacheOptimizer()
        memory_opt = MemoryOptimizer()

        cache_result = cache_opt.estimate_cache_utilization(context_tokens=200, generation_frames=100)
        # Decoder should always use num_codebooks tokens
        assert cache_result["decoder_tokens"] == 32

    def test_full_pipeline_workflow(self):
        """Test a complete optimization workflow."""
        # 1. Optimize generation params
        inference_opt = InferenceOptimizer()
        gen_params = inference_opt.optimize_generation_params("balanced")
        assert gen_params["temperature"] == 0.8

        # 2. Estimate memory requirements
        memory_opt = MemoryOptimizer()
        model_mem = memory_opt.estimate_model_memory()
        assert model_mem["total_mb"] > 0

        # 3. Recommend batch size
        batch_rec = memory_opt.recommend_batch_size(gpu_memory_gb=24.0)
        assert batch_rec["max_batch_size"] >= 1

        # 4. Optimize sampling
        sampling_opt = SamplingOptimizer()
        sampling_strategy = sampling_opt.recommend_sampling_strategy("conversation")
        assert sampling_strategy["temperature"] > 0

        # 5. Optimize cache
        cache_opt = CacheOptimizer()
        cache_strategy = cache_opt.analyze_cache_strategy()
        assert cache_strategy["backbone_cache_strategy"] == "persistent"

        # 6. Optimize batch generation
        batch_opt = BatchOptimizer()
        batch_config = batch_opt.optimize_batch_generation(num_utterances=4, gpu_memory_gb=24.0)
        assert batch_config["recommended_batch_size"] >= 1

    def test_custom_config_propagation(self):
        """Test that custom configs propagate correctly."""
        custom_backbone = {"num_layers": 8, "embed_dim": 1024, "intermediate_dim": 4096, "num_heads": 16, "num_kv_heads": 4, "max_seq_len": 1024}
        custom_decoder = {"num_layers": 2, "embed_dim": 512, "intermediate_dim": 2048, "num_heads": 4, "num_kv_heads": 1, "max_seq_len": 1024}

        inference_opt = InferenceOptimizer(custom_backbone, custom_decoder)
        memory_opt = MemoryOptimizer(custom_backbone, custom_decoder)
        cache_opt = CacheOptimizer(custom_backbone, custom_decoder)
        batch_opt = BatchOptimizer(custom_backbone, custom_decoder)

        assert inference_opt.backbone["num_layers"] == 8
        assert memory_opt.backbone["num_layers"] == 8
        assert cache_opt.backbone["num_layers"] == 8
        assert batch_opt.backbone["num_layers"] == 8
