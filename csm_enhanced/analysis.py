"""
CSM Architecture Analysis Module

Pure-Python analysis tools for the Conversational Speech Model.
No external dependencies - uses only Python stdlib.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Any
import math


DEFAULT_BACKBONE = {
    "num_layers": 16,
    "num_heads": 32,
    "num_kv_heads": 8,
    "embed_dim": 2048,
    "intermediate_dim": 8192,
    "max_seq_len": 2048,
    "rope_base": 500000,
    "scale_factor": 32,
    "vocab_size": 128256
}

DEFAULT_DECODER = {
    "num_layers": 4,
    "num_heads": 8,
    "num_kv_heads": 2,
    "embed_dim": 1024,
    "intermediate_dim": 8192,
    "max_seq_len": 2048,
    "rope_base": 500000,
    "scale_factor": 32,
    "vocab_size": 128256
}


class ArchitectureAnalyzer:
    """Analyze CSM's dual-transformer architecture."""

    def __init__(self, backbone_config: Optional[Dict] = None, decoder_config: Optional[Dict] = None):
        """Initialize with backbone and decoder configurations."""
        self.backbone_config = backbone_config if backbone_config is not None else DEFAULT_BACKBONE.copy()
        self.decoder_config = decoder_config if decoder_config is not None else DEFAULT_DECODER.copy()

        # Default CSM-1B settings
        self.text_vocab_size = 128256
        self.audio_vocab_size = 2051
        self.audio_num_codebooks = 32

    def analyze_architecture(self) -> Dict[str, Any]:
        """Analyze complete architecture with all components."""
        param_counts = self.count_parameters()

        return {
            "backbone_params": param_counts["backbone"],
            "decoder_params": param_counts["decoder"],
            "embedding_params": param_counts["text_embed"] + param_counts["audio_embed"],
            "projection_params": param_counts["projection"],
            "total_params": param_counts["total"],
            "backbone_config": self.backbone_config.copy(),
            "decoder_config": self.decoder_config.copy(),
            "text_vocab_size": self.text_vocab_size,
            "audio_vocab_size": self.audio_vocab_size,
            "audio_num_codebooks": self.audio_num_codebooks
        }

    def count_parameters(self) -> Dict[str, int]:
        """Count parameters for each component."""
        # Backbone transformer parameters
        backbone_embed = self.backbone_config["embed_dim"]
        backbone_inter = self.backbone_config["intermediate_dim"]
        backbone_layers = self.backbone_config["num_layers"]
        backbone_heads = self.backbone_config["num_heads"]
        backbone_kv_heads = self.backbone_config["num_kv_heads"]

        # Per-layer backbone: attention (q, k, v, o) + ffn (gate, up, down) + layernorm (2x)
        head_dim = backbone_embed // backbone_heads
        q_params = backbone_embed * backbone_embed
        k_params = backbone_embed * backbone_kv_heads * head_dim
        v_params = backbone_embed * backbone_kv_heads * head_dim
        o_params = backbone_embed * backbone_embed

        gate_params = backbone_embed * backbone_inter
        up_params = backbone_embed * backbone_inter
        down_params = backbone_inter * backbone_embed

        # LayerNorm: 2 * embed_dim per norm (weight + bias)
        ln_params = 2 * backbone_embed * 2  # 2 norms per layer

        backbone_layer_params = q_params + k_params + v_params + o_params + gate_params + up_params + down_params + ln_params
        backbone_params = backbone_layer_params * backbone_layers

        # Decoder transformer parameters
        decoder_embed = self.decoder_config["embed_dim"]
        decoder_inter = self.decoder_config["intermediate_dim"]
        decoder_layers = self.decoder_config["num_layers"]
        decoder_heads = self.decoder_config["num_heads"]
        decoder_kv_heads = self.decoder_config["num_kv_heads"]

        decoder_head_dim = decoder_embed // decoder_heads
        decoder_q_params = decoder_embed * decoder_embed
        decoder_k_params = decoder_embed * decoder_kv_heads * decoder_head_dim
        decoder_v_params = decoder_embed * decoder_kv_heads * decoder_head_dim
        decoder_o_params = decoder_embed * decoder_embed

        decoder_gate_params = decoder_embed * decoder_inter
        decoder_up_params = decoder_embed * decoder_inter
        decoder_down_params = decoder_inter * decoder_embed

        decoder_ln_params = 2 * decoder_embed * 2

        decoder_layer_params = decoder_q_params + decoder_k_params + decoder_v_params + decoder_o_params + decoder_gate_params + decoder_up_params + decoder_down_params + decoder_ln_params
        decoder_params = decoder_layer_params * decoder_layers

        # Embedding layers
        text_embed_params = self.text_vocab_size * backbone_embed
        audio_embed_params = self.audio_vocab_size * self.audio_num_codebooks * backbone_embed

        # Projection layer (backbone_dim -> decoder_dim, no bias)
        projection_params = backbone_embed * decoder_embed

        # Codebook0 head (backbone_dim -> audio_vocab_size, no bias)
        codebook0_head_params = backbone_embed * self.audio_vocab_size

        # Audio head (31 codebooks, decoder_dim -> audio_vocab_size per codebook)
        audio_head_params = (self.audio_num_codebooks - 1) * decoder_embed * self.audio_vocab_size

        total_params = (backbone_params + decoder_params + text_embed_params +
                       audio_embed_params + projection_params +
                       codebook0_head_params + audio_head_params)

        return {
            "backbone": backbone_params,
            "decoder": decoder_params,
            "text_embed": text_embed_params,
            "audio_embed": audio_embed_params,
            "projection": projection_params,
            "codebook0_head": codebook0_head_params,
            "audio_head": audio_head_params,
            "total": total_params
        }

    def analyze_backbone(self) -> Dict[str, Any]:
        """Analyze backbone transformer details."""
        config = self.backbone_config
        head_dim = config["embed_dim"] // config["num_heads"]
        gqa_ratio = config["num_heads"] // config["num_kv_heads"]

        return {
            "num_layers": config["num_layers"],
            "num_heads": config["num_heads"],
            "num_kv_heads": config["num_kv_heads"],
            "embed_dim": config["embed_dim"],
            "intermediate_dim": config["intermediate_dim"],
            "head_dim": head_dim,
            "gqa_ratio": gqa_ratio,
            "max_seq_len": config["max_seq_len"],
            "rope_base": config["rope_base"],
            "scale_factor": config["scale_factor"],
            "vocab_size": config["vocab_size"]
        }

    def analyze_decoder(self) -> Dict[str, Any]:
        """Analyze decoder transformer details."""
        config = self.decoder_config
        head_dim = config["embed_dim"] // config["num_heads"]
        gqa_ratio = config["num_heads"] // config["num_kv_heads"]

        return {
            "num_layers": config["num_layers"],
            "num_heads": config["num_heads"],
            "num_kv_heads": config["num_kv_heads"],
            "embed_dim": config["embed_dim"],
            "intermediate_dim": config["intermediate_dim"],
            "head_dim": head_dim,
            "gqa_ratio": gqa_ratio,
            "max_seq_len": config["max_seq_len"],
            "rope_base": config["rope_base"],
            "scale_factor": config["scale_factor"],
            "vocab_size": config["vocab_size"]
        }

    def compare_configs(self, other_backbone: Optional[Dict] = None,
                       other_decoder: Optional[Dict] = None) -> Dict[str, Any]:
        """Compare current configs with alternative configs."""
        other_backbone = other_backbone if other_backbone is not None else self.backbone_config
        other_decoder = other_decoder if other_decoder is not None else self.decoder_config

        # Create temporary analyzer with other configs
        other = ArchitectureAnalyzer(other_backbone, other_decoder)

        current_params = self.count_parameters()
        other_params = other.count_parameters()

        return {
            "current_total_params": current_params["total"],
            "other_total_params": other_params["total"],
            "param_difference": other_params["total"] - current_params["total"],
            "param_ratio": other_params["total"] / current_params["total"] if current_params["total"] > 0 else 0,
            "backbone_difference": other_params["backbone"] - current_params["backbone"],
            "decoder_difference": other_params["decoder"] - current_params["decoder"],
            "current_backbone_config": self.backbone_config.copy(),
            "other_backbone_config": other_backbone.copy(),
            "current_decoder_config": self.decoder_config.copy(),
            "other_decoder_config": other_decoder.copy()
        }


class AttentionAnalyzer:
    """Analyze attention patterns in CSM."""

    def __init__(self, backbone_config: Optional[Dict] = None, decoder_config: Optional[Dict] = None):
        """Initialize with backbone and decoder configurations."""
        self.backbone_config = backbone_config if backbone_config is not None else DEFAULT_BACKBONE.copy()
        self.decoder_config = decoder_config if decoder_config is not None else DEFAULT_DECODER.copy()

    def analyze_gqa_efficiency(self) -> Dict[str, Any]:
        """Analyze Grouped Query Attention efficiency."""
        backbone_ratio = self.backbone_config["num_heads"] // self.backbone_config["num_kv_heads"]
        decoder_ratio = self.decoder_config["num_heads"] // self.decoder_config["num_kv_heads"]

        # Memory reduction: GQA uses fewer KV heads
        backbone_full_kv = self.backbone_config["num_heads"]
        backbone_gqa_kv = self.backbone_config["num_kv_heads"]
        backbone_memory_ratio = backbone_gqa_kv / backbone_full_kv

        decoder_full_kv = self.decoder_config["num_heads"]
        decoder_gqa_kv = self.decoder_config["num_kv_heads"]
        decoder_memory_ratio = decoder_gqa_kv / decoder_full_kv

        return {
            "backbone_gqa_ratio": backbone_ratio,
            "decoder_gqa_ratio": decoder_ratio,
            "backbone_num_heads": self.backbone_config["num_heads"],
            "backbone_num_kv_heads": self.backbone_config["num_kv_heads"],
            "decoder_num_heads": self.decoder_config["num_heads"],
            "decoder_num_kv_heads": self.decoder_config["num_kv_heads"],
            "backbone_memory_reduction": 1.0 - backbone_memory_ratio,
            "decoder_memory_reduction": 1.0 - decoder_memory_ratio,
            "backbone_memory_ratio": backbone_memory_ratio,
            "decoder_memory_ratio": decoder_memory_ratio
        }

    def analyze_causal_mask(self, seq_len: int = 2048) -> Dict[str, Any]:
        """Analyze causal mask properties."""
        # Causal mask is lower triangular
        total_entries = seq_len * seq_len
        active_entries = seq_len * (seq_len + 1) // 2  # Lower triangle including diagonal
        sparsity = 1.0 - (active_entries / total_entries)

        return {
            "seq_len": seq_len,
            "total_entries": total_entries,
            "active_entries": active_entries,
            "masked_entries": total_entries - active_entries,
            "sparsity": sparsity,
            "density": active_entries / total_entries,
            "mask_type": "lower_triangular"
        }

    def estimate_attention_memory(self, seq_len: int = 512, batch_size: int = 1) -> Dict[str, Any]:
        """Estimate attention memory usage in bytes."""
        # Attention memory for KV cache
        # Per layer: (batch, num_kv_heads, seq_len, head_dim) for K and V

        backbone_head_dim = self.backbone_config["embed_dim"] // self.backbone_config["num_heads"]
        backbone_kv_heads = self.backbone_config["num_kv_heads"]
        backbone_layers = self.backbone_config["num_layers"]

        # bfloat16 = 2 bytes per element
        bytes_per_element = 2

        # K cache: (batch, num_kv_heads, seq_len, head_dim)
        backbone_k_cache = batch_size * backbone_kv_heads * seq_len * backbone_head_dim * bytes_per_element
        backbone_v_cache = backbone_k_cache  # Same size
        backbone_total_per_layer = backbone_k_cache + backbone_v_cache
        backbone_total = backbone_total_per_layer * backbone_layers

        decoder_head_dim = self.decoder_config["embed_dim"] // self.decoder_config["num_heads"]
        decoder_kv_heads = self.decoder_config["num_kv_heads"]
        decoder_layers = self.decoder_config["num_layers"]

        decoder_k_cache = batch_size * decoder_kv_heads * seq_len * decoder_head_dim * bytes_per_element
        decoder_v_cache = decoder_k_cache
        decoder_total_per_layer = decoder_k_cache + decoder_v_cache
        decoder_total = decoder_total_per_layer * decoder_layers

        total_memory = backbone_total + decoder_total

        return {
            "batch_size": batch_size,
            "seq_len": seq_len,
            "bytes_per_element": bytes_per_element,
            "backbone_kv_cache_bytes": backbone_total,
            "decoder_kv_cache_bytes": decoder_total,
            "total_kv_cache_bytes": total_memory,
            "backbone_kv_cache_mb": backbone_total / (1024 * 1024),
            "decoder_kv_cache_mb": decoder_total / (1024 * 1024),
            "total_kv_cache_mb": total_memory / (1024 * 1024)
        }

    def analyze_rope_config(self) -> Dict[str, Any]:
        """Analyze Rotary Position Embedding configuration."""
        return {
            "backbone_rope_base": self.backbone_config["rope_base"],
            "backbone_scale_factor": self.backbone_config["scale_factor"],
            "backbone_max_seq_len": self.backbone_config["max_seq_len"],
            "decoder_rope_base": self.decoder_config["rope_base"],
            "decoder_scale_factor": self.decoder_config["scale_factor"],
            "decoder_max_seq_len": self.decoder_config["max_seq_len"],
            "rope_type": "rotary_position_embedding"
        }


class CodebookAnalyzer:
    """Analyze the multi-codebook audio structure."""

    def __init__(self, audio_vocab_size: int = 2051, num_codebooks: int = 32):
        """Initialize with audio tokenizer settings."""
        self.audio_vocab_size = audio_vocab_size
        self.num_codebooks = num_codebooks

    def analyze_codebook_structure(self) -> Dict[str, Any]:
        """Analyze codebook structure and capacity."""
        total_audio_tokens = self.audio_vocab_size * self.num_codebooks
        bits_per_codebook = math.log2(self.audio_vocab_size)
        total_bits_per_frame = bits_per_codebook * self.num_codebooks

        return {
            "audio_vocab_size": self.audio_vocab_size,
            "num_codebooks": self.num_codebooks,
            "total_audio_tokens": total_audio_tokens,
            "bits_per_codebook": bits_per_codebook,
            "total_bits_per_frame": total_bits_per_frame,
            "codebook_indices": list(range(self.num_codebooks))
        }

    def estimate_audio_quality(self, duration_seconds: float = 1.0,
                              frame_rate_ms: int = 80) -> Dict[str, Any]:
        """Estimate audio quality metrics."""
        frames_per_second = 1000 / frame_rate_ms
        num_frames = round(duration_seconds * frames_per_second)

        bits_per_codebook = math.log2(self.audio_vocab_size)
        total_bits_per_frame = bits_per_codebook * self.num_codebooks
        total_bits = total_bits_per_frame * num_frames

        bitrate_kbps = (total_bits / duration_seconds) / 1000 if duration_seconds > 0 else 0

        return {
            "duration_seconds": duration_seconds,
            "frame_rate_ms": frame_rate_ms,
            "frames_per_second": frames_per_second,
            "num_frames": num_frames,
            "bits_per_frame": total_bits_per_frame,
            "total_bits": total_bits,
            "bitrate_kbps": bitrate_kbps,
            "sample_rate": 24000,  # Mimi uses 24kHz
            "compression_ratio": (24000 * 16 * duration_seconds) / total_bits if total_bits > 0 else 0
        }

    def analyze_generation_strategy(self) -> Dict[str, str]:
        """Explain the generation strategy for codebooks."""
        return {
            "codebook0_generator": "backbone",
            "codebook0_method": "direct_projection_from_backbone_output",
            "codebooks_1_to_31_generator": "decoder",
            "codebooks_1_to_31_method": "autoregressive_sequential_generation",
            "generation_order": "codebook0_first_then_1_through_31_sequentially",
            "frame_structure": f"33_tokens_per_frame ({self.num_codebooks}_codebooks + 1_text_token)",
            "backbone_role": "processes_context_and_generates_codebook0",
            "decoder_role": "generates_remaining_31_codebooks_autoregressively"
        }

    def compare_codebook_configs(self, other_vocab_size: int,
                                other_num_codebooks: int) -> Dict[str, Any]:
        """Compare current config with alternative configuration."""
        current_bits_per_frame = math.log2(self.audio_vocab_size) * self.num_codebooks
        other_bits_per_frame = math.log2(other_vocab_size) * other_num_codebooks

        current_total_tokens = self.audio_vocab_size * self.num_codebooks
        other_total_tokens = other_vocab_size * other_num_codebooks

        return {
            "current_vocab_size": self.audio_vocab_size,
            "current_num_codebooks": self.num_codebooks,
            "current_bits_per_frame": current_bits_per_frame,
            "current_total_tokens": current_total_tokens,
            "other_vocab_size": other_vocab_size,
            "other_num_codebooks": other_num_codebooks,
            "other_bits_per_frame": other_bits_per_frame,
            "other_total_tokens": other_total_tokens,
            "bits_difference": other_bits_per_frame - current_bits_per_frame,
            "tokens_difference": other_total_tokens - current_total_tokens,
            "quality_ratio": other_bits_per_frame / current_bits_per_frame if current_bits_per_frame > 0 else 0
        }


class ConversationAnalyzer:
    """Analyze conversation context structure."""

    def __init__(self, max_seq_len: int = 2048, frame_rate_ms: int = 80,
                 num_codebooks: int = 32):
        """Initialize with context window settings."""
        self.max_seq_len = max_seq_len
        self.frame_rate_ms = frame_rate_ms
        self.num_codebooks = num_codebooks
        self.tokens_per_frame = num_codebooks + 1  # 32 codebooks + 1 text

    def estimate_context_tokens(self, text_length: int = 100,
                               audio_duration_ms: int = 5000) -> Dict[str, Any]:
        """Estimate token usage for text and audio."""
        # Text: each text token takes one frame with text in last column
        text_tokens = text_length
        text_frames = text_length

        # Audio: 80ms per frame
        audio_frames = audio_duration_ms // self.frame_rate_ms

        # Each frame has 33 tokens (32 codebooks + 1 text)
        text_total_tokens = text_frames * self.tokens_per_frame
        audio_total_tokens = audio_frames * self.tokens_per_frame
        total_tokens = text_total_tokens + audio_total_tokens

        return {
            "text_length": text_length,
            "text_frames": text_frames,
            "text_tokens": text_total_tokens,
            "audio_duration_ms": audio_duration_ms,
            "audio_frames": audio_frames,
            "audio_tokens": audio_total_tokens,
            "total_tokens": total_tokens,
            "tokens_per_frame": self.tokens_per_frame
        }

    def analyze_context_budget(self, segments: List[Dict[str, int]]) -> Dict[str, Any]:
        """Analyze token budget for multiple conversation segments."""
        total_tokens = 0

        for segment in segments:
            text_length = segment.get("text_length", 0)
            audio_duration_ms = segment.get("audio_duration_ms", 0)

            text_frames = text_length
            audio_frames = audio_duration_ms // self.frame_rate_ms
            segment_tokens = (text_frames + audio_frames) * self.tokens_per_frame
            total_tokens += segment_tokens

        remaining_budget = self.max_seq_len - total_tokens
        max_generation_frames = remaining_budget // self.tokens_per_frame if remaining_budget > 0 else 0

        return {
            "num_segments": len(segments),
            "total_tokens": total_tokens,
            "max_seq_len": self.max_seq_len,
            "remaining_budget": remaining_budget,
            "max_generation_frames": max_generation_frames,
            "max_generation_duration_ms": max_generation_frames * self.frame_rate_ms,
            "budget_utilization": total_tokens / self.max_seq_len if self.max_seq_len > 0 else 0
        }

    def estimate_max_generation_length(self, context_tokens: int = 500) -> Dict[str, Any]:
        """Estimate maximum generation length given context."""
        remaining_tokens = self.max_seq_len - context_tokens
        remaining_frames = remaining_tokens // self.tokens_per_frame if remaining_tokens > 0 else 0
        max_duration_ms = remaining_frames * self.frame_rate_ms

        return {
            "context_tokens": context_tokens,
            "max_seq_len": self.max_seq_len,
            "remaining_tokens": remaining_tokens,
            "remaining_frames": remaining_frames,
            "max_duration_ms": max_duration_ms,
            "max_duration_seconds": max_duration_ms / 1000,
            "tokens_per_frame": self.tokens_per_frame
        }

    def analyze_multi_speaker(self, num_speakers: int = 2,
                             avg_segment_length_ms: int = 5000) -> Dict[str, Any]:
        """Analyze multi-speaker conversation capacity."""
        # Assume equal distribution among speakers
        avg_text_length = 10  # Rough estimate for short conversational turns

        segment_frames = avg_text_length + (avg_segment_length_ms // self.frame_rate_ms)
        segment_tokens = segment_frames * self.tokens_per_frame

        # Total segments that fit in context, then divide by speakers
        max_total_segments = self.max_seq_len // segment_tokens if segment_tokens > 0 else 0
        max_segments_per_speaker = max_total_segments // num_speakers if num_speakers > 0 else 0

        total_conversation_duration_ms = max_total_segments * avg_segment_length_ms

        return {
            "num_speakers": num_speakers,
            "avg_segment_length_ms": avg_segment_length_ms,
            "tokens_per_segment": segment_tokens,
            "max_segments_per_speaker": max_segments_per_speaker,
            "max_total_segments": max_total_segments,
            "total_conversation_duration_ms": total_conversation_duration_ms,
            "total_conversation_duration_seconds": total_conversation_duration_ms / 1000,
            "max_seq_len": self.max_seq_len
        }


class TokenizerAnalyzer:
    """Analyze text and audio tokenizer properties."""

    def __init__(self, text_vocab_size: int = 128256, audio_vocab_size: int = 2051,
                 num_codebooks: int = 32, sample_rate: int = 24000):
        """Initialize with tokenizer settings."""
        self.text_vocab_size = text_vocab_size
        self.audio_vocab_size = audio_vocab_size
        self.num_codebooks = num_codebooks
        self.sample_rate = sample_rate

    def analyze_text_tokenizer(self) -> Dict[str, Any]:
        """Analyze text tokenizer properties."""
        # Llama 3.2 tokenizer from HuggingFace
        bits_per_token = math.log2(self.text_vocab_size)

        return {
            "vocab_size": self.text_vocab_size,
            "bits_per_token": bits_per_token,
            "tokenizer_type": "llama_3.2_bpe",
            "source": "huggingface",
            "special_tokens": ["<|begin_of_text|>", "<|end_of_text|>", "<|eot_id|>"],
            "encoding_format": "byte_pair_encoding"
        }

    def analyze_audio_tokenizer(self) -> Dict[str, Any]:
        """Analyze audio tokenizer properties."""
        # Mimi audio tokenizer from Moshi
        bits_per_codebook = math.log2(self.audio_vocab_size)
        total_bits_per_frame = bits_per_codebook * self.num_codebooks

        # 80ms per frame = 12.5 frames per second
        frame_rate = 1000 / 80

        # Compression ratio vs raw audio (sample_rate * 16 bits)
        raw_bits_per_second = self.sample_rate * 16
        encoded_bits_per_second = total_bits_per_frame * frame_rate
        compression_ratio = raw_bits_per_second / encoded_bits_per_second if encoded_bits_per_second > 0 else 0

        return {
            "codebook_vocab_size": self.audio_vocab_size,
            "num_codebooks": self.num_codebooks,
            "bits_per_codebook": bits_per_codebook,
            "total_bits_per_frame": total_bits_per_frame,
            "sample_rate": self.sample_rate,
            "frame_rate_hz": frame_rate,
            "frame_duration_ms": 80,
            "tokenizer_type": "mimi_audio_codec",
            "source": "moshi",
            "compression_ratio": compression_ratio,
            "encoded_bitrate_kbps": (encoded_bits_per_second / 1000)
        }

    def analyze_embedding_table(self) -> Dict[str, Any]:
        """Analyze embedding table sizes."""
        # Default backbone embedding dimension
        backbone_embed_dim = 2048

        text_embedding_params = self.text_vocab_size * backbone_embed_dim
        audio_embedding_params = self.audio_vocab_size * self.num_codebooks * backbone_embed_dim
        total_embedding_params = text_embedding_params + audio_embedding_params

        # Memory in bytes (bfloat16 = 2 bytes)
        bytes_per_param = 2
        text_memory_mb = (text_embedding_params * bytes_per_param) / (1024 * 1024)
        audio_memory_mb = (audio_embedding_params * bytes_per_param) / (1024 * 1024)
        total_memory_mb = (total_embedding_params * bytes_per_param) / (1024 * 1024)

        return {
            "text_vocab_size": self.text_vocab_size,
            "audio_vocab_size": self.audio_vocab_size,
            "num_codebooks": self.num_codebooks,
            "embedding_dim": backbone_embed_dim,
            "text_embedding_params": text_embedding_params,
            "audio_embedding_params": audio_embedding_params,
            "total_embedding_params": total_embedding_params,
            "text_memory_mb": text_memory_mb,
            "audio_memory_mb": audio_memory_mb,
            "total_memory_mb": total_memory_mb
        }

    def compare_tokenizers(self, other_text_vocab: int, other_audio_vocab: int,
                          other_codebooks: int) -> Dict[str, Any]:
        """Compare current tokenizer config with alternative."""
        current_text_bits = math.log2(self.text_vocab_size)
        other_text_bits = math.log2(other_text_vocab)

        current_audio_bits = math.log2(self.audio_vocab_size) * self.num_codebooks
        other_audio_bits = math.log2(other_audio_vocab) * other_codebooks

        backbone_embed_dim = 2048
        current_total_params = (self.text_vocab_size + self.audio_vocab_size * self.num_codebooks) * backbone_embed_dim
        other_total_params = (other_text_vocab + other_audio_vocab * other_codebooks) * backbone_embed_dim

        return {
            "current_text_vocab": self.text_vocab_size,
            "current_audio_vocab": self.audio_vocab_size,
            "current_num_codebooks": self.num_codebooks,
            "current_text_bits": current_text_bits,
            "current_audio_bits_per_frame": current_audio_bits,
            "current_total_embedding_params": current_total_params,
            "other_text_vocab": other_text_vocab,
            "other_audio_vocab": other_audio_vocab,
            "other_num_codebooks": other_codebooks,
            "other_text_bits": other_text_bits,
            "other_audio_bits_per_frame": other_audio_bits,
            "other_total_embedding_params": other_total_params,
            "text_bits_difference": other_text_bits - current_text_bits,
            "audio_bits_difference": other_audio_bits - current_audio_bits,
            "params_difference": other_total_params - current_total_params,
            "params_ratio": other_total_params / current_total_params if current_total_params > 0 else 0
        }
