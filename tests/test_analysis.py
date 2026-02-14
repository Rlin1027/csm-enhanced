"""
Comprehensive tests for CSM analysis module.
"""

import pytest
import math
from csm_enhanced.analysis import (
    ArchitectureAnalyzer,
    AttentionAnalyzer,
    CodebookAnalyzer,
    ConversationAnalyzer,
    TokenizerAnalyzer,
    DEFAULT_BACKBONE,
    DEFAULT_DECODER
)


class TestArchitectureAnalyzer:
    """Test ArchitectureAnalyzer class."""

    def test_init_default_configs(self):
        """Test initialization with default configs."""
        analyzer = ArchitectureAnalyzer()
        assert analyzer.backbone_config == DEFAULT_BACKBONE
        assert analyzer.decoder_config == DEFAULT_DECODER
        assert analyzer.text_vocab_size == 128256
        assert analyzer.audio_vocab_size == 2051
        assert analyzer.audio_num_codebooks == 32

    def test_init_custom_configs(self):
        """Test initialization with custom configs."""
        custom_backbone = {"num_layers": 8, "num_heads": 16, "num_kv_heads": 4,
                          "embed_dim": 1024, "intermediate_dim": 4096,
                          "max_seq_len": 1024, "rope_base": 10000,
                          "scale_factor": 16, "vocab_size": 50000}
        custom_decoder = {"num_layers": 2, "num_heads": 4, "num_kv_heads": 1,
                         "embed_dim": 512, "intermediate_dim": 2048,
                         "max_seq_len": 1024, "rope_base": 10000,
                         "scale_factor": 16, "vocab_size": 50000}
        analyzer = ArchitectureAnalyzer(custom_backbone, custom_decoder)
        assert analyzer.backbone_config == custom_backbone
        assert analyzer.decoder_config == custom_decoder

    def test_analyze_architecture(self):
        """Test full architecture analysis."""
        analyzer = ArchitectureAnalyzer()
        result = analyzer.analyze_architecture()

        assert "backbone_params" in result
        assert "decoder_params" in result
        assert "embedding_params" in result
        assert "projection_params" in result
        assert "total_params" in result
        assert "backbone_config" in result
        assert "decoder_config" in result
        assert result["text_vocab_size"] == 128256
        assert result["audio_vocab_size"] == 2051
        assert result["audio_num_codebooks"] == 32

    def test_count_parameters_structure(self):
        """Test parameter counting returns all components."""
        analyzer = ArchitectureAnalyzer()
        params = analyzer.count_parameters()

        required_keys = ["backbone", "decoder", "text_embed", "audio_embed",
                        "projection", "codebook0_head", "audio_head", "total"]
        for key in required_keys:
            assert key in params
            assert isinstance(params[key], int)
            assert params[key] > 0

    def test_count_parameters_total_sum(self):
        """Test that total params equals sum of components."""
        analyzer = ArchitectureAnalyzer()
        params = analyzer.count_parameters()

        component_sum = (params["backbone"] + params["decoder"] +
                        params["text_embed"] + params["audio_embed"] +
                        params["projection"] + params["codebook0_head"] +
                        params["audio_head"])
        assert params["total"] == component_sum

    def test_analyze_backbone(self):
        """Test backbone analysis."""
        analyzer = ArchitectureAnalyzer()
        result = analyzer.analyze_backbone()

        assert result["num_layers"] == 16
        assert result["num_heads"] == 32
        assert result["num_kv_heads"] == 8
        assert result["embed_dim"] == 2048
        assert result["intermediate_dim"] == 8192
        assert result["head_dim"] == 64  # 2048 / 32
        assert result["gqa_ratio"] == 4  # 32 / 8
        assert result["max_seq_len"] == 2048
        assert result["rope_base"] == 500000

    def test_analyze_decoder(self):
        """Test decoder analysis."""
        analyzer = ArchitectureAnalyzer()
        result = analyzer.analyze_decoder()

        assert result["num_layers"] == 4
        assert result["num_heads"] == 8
        assert result["num_kv_heads"] == 2
        assert result["embed_dim"] == 1024
        assert result["intermediate_dim"] == 8192
        assert result["head_dim"] == 128  # 1024 / 8
        assert result["gqa_ratio"] == 4  # 8 / 2

    def test_compare_configs_same(self):
        """Test config comparison with same configs."""
        analyzer = ArchitectureAnalyzer()
        result = analyzer.compare_configs()

        assert result["current_total_params"] == result["other_total_params"]
        assert result["param_difference"] == 0
        assert result["param_ratio"] == 1.0
        assert result["backbone_difference"] == 0
        assert result["decoder_difference"] == 0

    def test_compare_configs_different(self):
        """Test config comparison with different configs."""
        analyzer = ArchitectureAnalyzer()
        other_backbone = DEFAULT_BACKBONE.copy()
        other_backbone["num_layers"] = 32  # Double the layers

        result = analyzer.compare_configs(other_backbone=other_backbone)

        assert result["other_total_params"] > result["current_total_params"]
        assert result["param_difference"] > 0
        assert result["param_ratio"] > 1.0
        assert result["backbone_difference"] > 0

    def test_parameter_scaling_with_layers(self):
        """Test that parameters scale linearly with layers."""
        config_8_layers = DEFAULT_BACKBONE.copy()
        config_8_layers["num_layers"] = 8
        config_16_layers = DEFAULT_BACKBONE.copy()
        config_16_layers["num_layers"] = 16

        analyzer_8 = ArchitectureAnalyzer(config_8_layers, DEFAULT_DECODER)
        analyzer_16 = ArchitectureAnalyzer(config_16_layers, DEFAULT_DECODER)

        params_8 = analyzer_8.count_parameters()
        params_16 = analyzer_16.count_parameters()

        # Backbone should double, others stay same
        assert params_16["backbone"] == params_8["backbone"] * 2
        assert params_16["decoder"] == params_8["decoder"]


class TestAttentionAnalyzer:
    """Test AttentionAnalyzer class."""

    def test_init_default(self):
        """Test initialization with defaults."""
        analyzer = AttentionAnalyzer()
        assert analyzer.backbone_config == DEFAULT_BACKBONE
        assert analyzer.decoder_config == DEFAULT_DECODER

    def test_analyze_gqa_efficiency(self):
        """Test GQA efficiency analysis."""
        analyzer = AttentionAnalyzer()
        result = analyzer.analyze_gqa_efficiency()

        assert result["backbone_gqa_ratio"] == 4  # 32 / 8
        assert result["decoder_gqa_ratio"] == 4  # 8 / 2
        assert result["backbone_num_heads"] == 32
        assert result["backbone_num_kv_heads"] == 8
        assert result["decoder_num_heads"] == 8
        assert result["decoder_num_kv_heads"] == 2

        # Memory reduction should be 0.75 (using 8 instead of 32 heads)
        assert result["backbone_memory_reduction"] == 0.75
        assert result["backbone_memory_ratio"] == 0.25

    def test_analyze_causal_mask_default(self):
        """Test causal mask analysis with default seq_len."""
        analyzer = AttentionAnalyzer()
        result = analyzer.analyze_causal_mask()

        assert result["seq_len"] == 2048
        assert result["total_entries"] == 2048 * 2048
        assert result["active_entries"] == 2048 * 2049 // 2
        assert result["mask_type"] == "lower_triangular"
        assert 0 < result["sparsity"] < 1
        assert abs(result["sparsity"] - 0.5) < 0.01  # Approximately 50% sparse

    def test_analyze_causal_mask_custom_seq_len(self):
        """Test causal mask with custom sequence length."""
        analyzer = AttentionAnalyzer()
        result = analyzer.analyze_causal_mask(seq_len=512)

        assert result["seq_len"] == 512
        assert result["total_entries"] == 512 * 512
        assert result["active_entries"] == 512 * 513 // 2
        assert result["masked_entries"] == result["total_entries"] - result["active_entries"]

    def test_estimate_attention_memory_default(self):
        """Test attention memory estimation with defaults."""
        analyzer = AttentionAnalyzer()
        result = analyzer.estimate_attention_memory()

        assert result["batch_size"] == 1
        assert result["seq_len"] == 512
        assert result["bytes_per_element"] == 2
        assert result["backbone_kv_cache_bytes"] > 0
        assert result["decoder_kv_cache_bytes"] > 0
        assert result["total_kv_cache_bytes"] > 0
        assert result["total_kv_cache_mb"] > 0

    def test_estimate_attention_memory_batch_scaling(self):
        """Test memory scales linearly with batch size."""
        analyzer = AttentionAnalyzer()
        result_batch1 = analyzer.estimate_attention_memory(batch_size=1)
        result_batch4 = analyzer.estimate_attention_memory(batch_size=4)

        assert result_batch4["total_kv_cache_bytes"] == result_batch1["total_kv_cache_bytes"] * 4

    def test_estimate_attention_memory_seq_len_scaling(self):
        """Test memory scales linearly with sequence length."""
        analyzer = AttentionAnalyzer()
        result_512 = analyzer.estimate_attention_memory(seq_len=512)
        result_1024 = analyzer.estimate_attention_memory(seq_len=1024)

        assert result_1024["total_kv_cache_bytes"] == result_512["total_kv_cache_bytes"] * 2

    def test_analyze_rope_config(self):
        """Test RoPE configuration analysis."""
        analyzer = AttentionAnalyzer()
        result = analyzer.analyze_rope_config()

        assert result["backbone_rope_base"] == 500000
        assert result["backbone_scale_factor"] == 32
        assert result["backbone_max_seq_len"] == 2048
        assert result["decoder_rope_base"] == 500000
        assert result["decoder_scale_factor"] == 32
        assert result["rope_type"] == "rotary_position_embedding"


class TestCodebookAnalyzer:
    """Test CodebookAnalyzer class."""

    def test_init_default(self):
        """Test initialization with defaults."""
        analyzer = CodebookAnalyzer()
        assert analyzer.audio_vocab_size == 2051
        assert analyzer.num_codebooks == 32

    def test_init_custom(self):
        """Test initialization with custom values."""
        analyzer = CodebookAnalyzer(audio_vocab_size=1024, num_codebooks=16)
        assert analyzer.audio_vocab_size == 1024
        assert analyzer.num_codebooks == 16

    def test_analyze_codebook_structure(self):
        """Test codebook structure analysis."""
        analyzer = CodebookAnalyzer()
        result = analyzer.analyze_codebook_structure()

        assert result["audio_vocab_size"] == 2051
        assert result["num_codebooks"] == 32
        assert result["total_audio_tokens"] == 2051 * 32
        assert result["bits_per_codebook"] == pytest.approx(math.log2(2051), rel=1e-9)
        assert result["total_bits_per_frame"] == pytest.approx(math.log2(2051) * 32, rel=1e-9)
        assert len(result["codebook_indices"]) == 32

    def test_estimate_audio_quality_default(self):
        """Test audio quality estimation with defaults."""
        analyzer = CodebookAnalyzer()
        result = analyzer.estimate_audio_quality()

        assert result["duration_seconds"] == 1.0
        assert result["frame_rate_ms"] == 80
        assert result["frames_per_second"] == 12.5
        assert result["num_frames"] == 12
        assert result["bitrate_kbps"] > 0
        assert result["sample_rate"] == 24000
        assert result["compression_ratio"] > 0

    def test_estimate_audio_quality_custom_duration(self):
        """Test audio quality with custom duration."""
        analyzer = CodebookAnalyzer()
        result = analyzer.estimate_audio_quality(duration_seconds=5.0)

        assert result["duration_seconds"] == 5.0
        assert result["num_frames"] == 62  # 5.0 * 12.5 frames/sec

    def test_estimate_audio_quality_scaling(self):
        """Test audio quality metrics scale with duration."""
        analyzer = CodebookAnalyzer()
        result_1s = analyzer.estimate_audio_quality(duration_seconds=1.0)
        result_2s = analyzer.estimate_audio_quality(duration_seconds=2.0)

        # With rounding, 1s = 12 frames, 2s = 25 frames (12.5 * 2 = 25)
        assert result_2s["num_frames"] > result_1s["num_frames"]
        assert result_2s["total_bits"] > result_1s["total_bits"]
        assert result_2s["bitrate_kbps"] == pytest.approx(result_1s["bitrate_kbps"], rel=0.1)

    def test_analyze_generation_strategy(self):
        """Test generation strategy explanation."""
        analyzer = CodebookAnalyzer()
        result = analyzer.analyze_generation_strategy()

        assert result["codebook0_generator"] == "backbone"
        assert result["codebooks_1_to_31_generator"] == "decoder"
        assert "autoregressive" in result["codebooks_1_to_31_method"]
        assert "33_tokens_per_frame" in result["frame_structure"]

    def test_compare_codebook_configs_same(self):
        """Test comparison with same config."""
        analyzer = CodebookAnalyzer()
        result = analyzer.compare_codebook_configs(2051, 32)

        assert result["bits_difference"] == 0
        assert result["tokens_difference"] == 0
        assert result["quality_ratio"] == 1.0

    def test_compare_codebook_configs_different(self):
        """Test comparison with different config."""
        analyzer = CodebookAnalyzer()
        result = analyzer.compare_codebook_configs(4096, 16)

        assert result["current_vocab_size"] == 2051
        assert result["other_vocab_size"] == 4096
        assert result["bits_difference"] != 0
        assert result["tokens_difference"] != 0
        assert result["quality_ratio"] != 1.0


class TestConversationAnalyzer:
    """Test ConversationAnalyzer class."""

    def test_init_default(self):
        """Test initialization with defaults."""
        analyzer = ConversationAnalyzer()
        assert analyzer.max_seq_len == 2048
        assert analyzer.frame_rate_ms == 80
        assert analyzer.num_codebooks == 32
        assert analyzer.tokens_per_frame == 33

    def test_init_custom(self):
        """Test initialization with custom values."""
        analyzer = ConversationAnalyzer(max_seq_len=4096, frame_rate_ms=40, num_codebooks=16)
        assert analyzer.max_seq_len == 4096
        assert analyzer.frame_rate_ms == 40
        assert analyzer.num_codebooks == 16
        assert analyzer.tokens_per_frame == 17

    def test_estimate_context_tokens_text_only(self):
        """Test token estimation for text only."""
        analyzer = ConversationAnalyzer()
        result = analyzer.estimate_context_tokens(text_length=100, audio_duration_ms=0)

        assert result["text_length"] == 100
        assert result["text_frames"] == 100
        assert result["audio_frames"] == 0
        assert result["total_tokens"] == 100 * 33

    def test_estimate_context_tokens_audio_only(self):
        """Test token estimation for audio only."""
        analyzer = ConversationAnalyzer()
        result = analyzer.estimate_context_tokens(text_length=0, audio_duration_ms=5000)

        assert result["audio_duration_ms"] == 5000
        assert result["audio_frames"] == 62  # 5000 / 80
        assert result["text_frames"] == 0
        assert result["total_tokens"] == 62 * 33

    def test_estimate_context_tokens_mixed(self):
        """Test token estimation for mixed text and audio."""
        analyzer = ConversationAnalyzer()
        result = analyzer.estimate_context_tokens(text_length=50, audio_duration_ms=2000)

        assert result["text_frames"] == 50
        assert result["audio_frames"] == 25  # 2000 / 80
        assert result["total_tokens"] == (50 + 25) * 33

    def test_analyze_context_budget_empty(self):
        """Test context budget with no segments."""
        analyzer = ConversationAnalyzer()
        result = analyzer.analyze_context_budget([])

        assert result["num_segments"] == 0
        assert result["total_tokens"] == 0
        assert result["remaining_budget"] == 2048
        assert result["max_generation_frames"] == 2048 // 33

    def test_analyze_context_budget_single_segment(self):
        """Test context budget with single segment."""
        analyzer = ConversationAnalyzer()
        segments = [{"text_length": 50, "audio_duration_ms": 1000}]
        result = analyzer.analyze_context_budget(segments)

        assert result["num_segments"] == 1
        assert result["total_tokens"] > 0
        assert result["remaining_budget"] < 2048
        assert result["budget_utilization"] > 0

    def test_analyze_context_budget_multiple_segments(self):
        """Test context budget with multiple segments."""
        analyzer = ConversationAnalyzer()
        segments = [
            {"text_length": 50, "audio_duration_ms": 1000},
            {"text_length": 30, "audio_duration_ms": 500},
            {"text_length": 40, "audio_duration_ms": 800}
        ]
        result = analyzer.analyze_context_budget(segments)

        assert result["num_segments"] == 3
        assert result["total_tokens"] > 0
        assert result["max_generation_duration_ms"] >= 0

    def test_estimate_max_generation_length(self):
        """Test max generation length estimation."""
        analyzer = ConversationAnalyzer()
        result = analyzer.estimate_max_generation_length(context_tokens=500)

        assert result["context_tokens"] == 500
        assert result["remaining_tokens"] == 1548  # 2048 - 500
        assert result["remaining_frames"] == 1548 // 33
        assert result["max_duration_ms"] > 0
        assert result["max_duration_seconds"] > 0

    def test_estimate_max_generation_length_full_context(self):
        """Test max generation with full context."""
        analyzer = ConversationAnalyzer()
        result = analyzer.estimate_max_generation_length(context_tokens=2048)

        assert result["remaining_tokens"] == 0
        assert result["remaining_frames"] == 0
        assert result["max_duration_ms"] == 0

    def test_analyze_multi_speaker_default(self):
        """Test multi-speaker analysis with defaults."""
        analyzer = ConversationAnalyzer()
        result = analyzer.analyze_multi_speaker()

        assert result["num_speakers"] == 2
        assert result["avg_segment_length_ms"] == 5000
        assert result["max_segments_per_speaker"] >= 0  # May be 0 if segments are large
        assert result["tokens_per_segment"] > 0

    def test_analyze_multi_speaker_scaling(self):
        """Test multi-speaker scales correctly."""
        analyzer = ConversationAnalyzer()
        # Use smaller segments that fit multiple times in context
        result_2 = analyzer.analyze_multi_speaker(num_speakers=2, avg_segment_length_ms=200)
        result_4 = analyzer.analyze_multi_speaker(num_speakers=4, avg_segment_length_ms=200)

        # With more speakers, segments per speaker should decrease or stay same
        assert result_4["max_segments_per_speaker"] <= result_2["max_segments_per_speaker"]
        # Total segments should be positive for small segments
        assert result_2["max_total_segments"] > 0


class TestTokenizerAnalyzer:
    """Test TokenizerAnalyzer class."""

    def test_init_default(self):
        """Test initialization with defaults."""
        analyzer = TokenizerAnalyzer()
        assert analyzer.text_vocab_size == 128256
        assert analyzer.audio_vocab_size == 2051
        assert analyzer.num_codebooks == 32
        assert analyzer.sample_rate == 24000

    def test_init_custom(self):
        """Test initialization with custom values."""
        analyzer = TokenizerAnalyzer(text_vocab_size=50000, audio_vocab_size=1024,
                                     num_codebooks=16, sample_rate=16000)
        assert analyzer.text_vocab_size == 50000
        assert analyzer.audio_vocab_size == 1024
        assert analyzer.num_codebooks == 16
        assert analyzer.sample_rate == 16000

    def test_analyze_text_tokenizer(self):
        """Test text tokenizer analysis."""
        analyzer = TokenizerAnalyzer()
        result = analyzer.analyze_text_tokenizer()

        assert result["vocab_size"] == 128256
        assert result["bits_per_token"] == pytest.approx(math.log2(128256), rel=1e-9)
        assert result["tokenizer_type"] == "llama_3.2_bpe"
        assert result["source"] == "huggingface"
        assert len(result["special_tokens"]) > 0
        assert result["encoding_format"] == "byte_pair_encoding"

    def test_analyze_audio_tokenizer(self):
        """Test audio tokenizer analysis."""
        analyzer = TokenizerAnalyzer()
        result = analyzer.analyze_audio_tokenizer()

        assert result["codebook_vocab_size"] == 2051
        assert result["num_codebooks"] == 32
        assert result["sample_rate"] == 24000
        assert result["frame_rate_hz"] == 12.5
        assert result["frame_duration_ms"] == 80
        assert result["tokenizer_type"] == "mimi_audio_codec"
        assert result["compression_ratio"] > 0
        assert result["encoded_bitrate_kbps"] > 0

    def test_analyze_embedding_table(self):
        """Test embedding table analysis."""
        analyzer = TokenizerAnalyzer()
        result = analyzer.analyze_embedding_table()

        assert result["text_vocab_size"] == 128256
        assert result["audio_vocab_size"] == 2051
        assert result["num_codebooks"] == 32
        assert result["embedding_dim"] == 2048
        assert result["text_embedding_params"] > 0
        assert result["audio_embedding_params"] > 0
        assert result["total_embedding_params"] > 0
        assert result["text_memory_mb"] > 0
        assert result["audio_memory_mb"] > 0
        assert result["total_memory_mb"] > 0

    def test_compare_tokenizers_same(self):
        """Test tokenizer comparison with same config."""
        analyzer = TokenizerAnalyzer()
        result = analyzer.compare_tokenizers(128256, 2051, 32)

        assert result["text_bits_difference"] == 0
        assert result["audio_bits_difference"] == 0
        assert result["params_difference"] == 0
        assert result["params_ratio"] == 1.0

    def test_compare_tokenizers_different(self):
        """Test tokenizer comparison with different config."""
        analyzer = TokenizerAnalyzer()
        result = analyzer.compare_tokenizers(50000, 4096, 16)

        assert result["current_text_vocab"] == 128256
        assert result["other_text_vocab"] == 50000
        assert result["text_bits_difference"] != 0
        assert result["audio_bits_difference"] != 0
        assert result["params_difference"] != 0
        assert result["params_ratio"] != 1.0


class TestIntegration:
    """Integration tests across multiple analyzers."""

    def test_parameter_consistency(self):
        """Test parameter counts are consistent across analyzers."""
        arch_analyzer = ArchitectureAnalyzer()
        arch_result = arch_analyzer.count_parameters()

        # Verify all components contribute to total
        assert arch_result["total"] > 0
        assert arch_result["backbone"] > 0
        assert arch_result["decoder"] > 0

    def test_memory_consistency(self):
        """Test memory calculations are consistent."""
        attention_analyzer = AttentionAnalyzer()
        tokenizer_analyzer = TokenizerAnalyzer()

        attention_result = attention_analyzer.estimate_attention_memory()
        tokenizer_result = tokenizer_analyzer.analyze_embedding_table()

        # Both should report positive memory usage
        assert attention_result["total_kv_cache_mb"] > 0
        assert tokenizer_result["total_memory_mb"] > 0

    def test_token_budget_consistency(self):
        """Test token budgets are consistent."""
        conversation_analyzer = ConversationAnalyzer()

        context_result = conversation_analyzer.estimate_context_tokens(
            text_length=100, audio_duration_ms=5000
        )

        budget_result = conversation_analyzer.analyze_context_budget([
            {"text_length": 100, "audio_duration_ms": 5000}
        ])

        # Total tokens should match
        assert context_result["total_tokens"] == budget_result["total_tokens"]

    def test_codebook_token_consistency(self):
        """Test codebook and conversation token calculations match."""
        codebook_analyzer = CodebookAnalyzer()
        conversation_analyzer = ConversationAnalyzer()

        codebook_result = codebook_analyzer.analyze_codebook_structure()

        # Tokens per frame should match
        assert codebook_result["num_codebooks"] + 1 == conversation_analyzer.tokens_per_frame
