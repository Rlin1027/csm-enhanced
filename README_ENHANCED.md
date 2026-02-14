# CSM Enhanced

Enhanced toolkit for analyzing, optimizing, and benchmarking [Sesame AI Labs' Conversational Speech Model (CSM)](https://github.com/SesameAILabs/csm) — a dual-transformer architecture for conversational text-to-speech generation.

## Overview

CSM uses a backbone Llama 3.2 1B transformer paired with a decoder Llama 3.2 100M transformer to generate speech through 32 audio codebooks. This toolkit provides deep analysis of the architecture, optimization strategies for inference, and comprehensive benchmarking capabilities.

**Original project**: 14.5k+ stars, Apache-2.0 license. All original files remain untouched.

## Modules

### Analysis (`csm_enhanced.analysis`)

Deep architectural analysis of the dual-transformer speech model.

| Class | Description |
|-------|-------------|
| `ArchitectureAnalyzer` | Parameter counting, backbone/decoder analysis, layer-by-layer breakdown, config comparison |
| `AttentionAnalyzer` | GQA efficiency metrics, causal mask analysis, attention memory estimation, RoPE configuration |
| `CodebookAnalyzer` | Multi-codebook structure analysis, audio quality estimation, generation strategy profiling |
| `ConversationAnalyzer` | Context budget planning, token estimation, multi-speaker capacity analysis |
| `TokenizerAnalyzer` | Text/audio tokenizer properties, embedding table analysis, vocabulary coverage |

### Optimization (`csm_enhanced.optimization`)

Inference optimization strategies for the CSM generation pipeline.

| Class | Description |
|-------|-------------|
| `InferenceOptimizer` | Generation parameter tuning, latency estimation, autoregressive bottleneck analysis |
| `MemoryOptimizer` | Model/KV cache/activation memory profiling, batch size recommendations |
| `SamplingOptimizer` | Temperature/top-k analysis, task-specific strategies, codebook sampling optimization |
| `CacheOptimizer` | Backbone persistent + decoder reset-per-frame strategy, cache allocation planning |
| `BatchOptimizer` | Batch generation, context sharing, throughput estimation, pipeline configuration |

### Benchmark (`csm_enhanced.benchmark`)

Comprehensive benchmarking and reporting for CSM configurations.

| Class | Description |
|-------|-------------|
| `ModelBenchmark` | Config benchmarking, parameter counts, quality estimation, model cards |
| `InferenceBenchmark` | Generation speed, latency breakdown, throughput, memory bandwidth analysis |
| `QualityBenchmark` | Audio quality metrics, codebook capacity, generation diversity, naturalness scoring |
| `ScalingBenchmark` | Context/codebook/model scaling analysis, optimal configuration estimation |
| `BenchmarkReporter` | Full benchmark orchestration, summaries, recommendations, metrics export |

## Installation

```bash
git clone https://github.com/Rlin1027/csm-enhanced.git
cd csm-enhanced
pip install -r requirements.txt
```

## Quick Start

```python
from csm_enhanced import (
    ArchitectureAnalyzer,
    MemoryOptimizer,
    BenchmarkReporter,
)

# Analyze CSM architecture
analyzer = ArchitectureAnalyzer()
report = analyzer.analyze()
print(f"Total parameters: {report['total_parameters']:,}")
print(f"Backbone: {report['backbone']['total_params']:,} params")
print(f"Decoder: {report['decoder']['total_params']:,} params")

# Optimize memory usage
mem_opt = MemoryOptimizer()
profile = mem_opt.profile_memory()
print(f"Model memory: {profile['model_memory_mb']:.1f} MB")
print(f"Recommended batch size: {mem_opt.recommend_batch_size(gpu_memory_gb=8)}")

# Run benchmarks
reporter = BenchmarkReporter()
results = reporter.run_full_benchmark()
summary = reporter.generate_summary(results)
print(summary)
```

## Key Insights

- **Dual-transformer design**: Backbone (1B params, 16 layers) handles text+audio context; Decoder (100M params, 4 layers) generates codebooks 1-31 autoregressively
- **32 audio codebooks**: vocab_size=2051 each, Mimi tokenizer at 24kHz, frame rate = 12.5 fps (80ms/frame)
- **GQA efficiency**: Backbone uses 32 heads / 8 KV heads (4:1 ratio); Decoder uses 8 heads / 2 KV heads
- **Context limit**: max_seq_len=2048 frames shared between prompt context and generation
- **Watermarking**: SilentCipher imperceptible watermark at 44.1kHz for AI-generated audio traceability

## Testing

```bash
python3 -m pytest tests/ -v
```

**202 tests** across 3 test files, all passing.

## Project Structure

```
csm-enhanced/
├── models.py              # Original: Dual-transformer model definition
├── generator.py           # Original: Speech generation pipeline
├── watermarking.py        # Original: Audio watermarking
├── run_csm.py             # Original: Example conversation generation
├── csm_enhanced/          # Enhanced toolkit
│   ├── __init__.py        # Package exports (15 classes)
│   ├── analysis.py        # Architecture analysis module
│   ├── optimization.py    # Inference optimization module
│   └── benchmark.py       # Benchmarking module
└── tests/
    ├── test_analysis.py   # 50 tests
    ├── test_optimization.py  # 71 tests
    └── test_benchmark.py  # 81 tests
```

## License

Apache-2.0 (same as original CSM project)
