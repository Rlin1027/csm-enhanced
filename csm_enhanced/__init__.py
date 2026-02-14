"""CSM Enhanced - Analysis, Optimization & Benchmarking Tools for CSM.

Enhanced toolkit for analyzing, optimizing, and benchmarking
Sesame AI Labs' Conversational Speech Model (CSM) architecture.
"""

from .analysis import (
    ArchitectureAnalyzer,
    AttentionAnalyzer,
    CodebookAnalyzer,
    ConversationAnalyzer,
    TokenizerAnalyzer,
)
from .optimization import (
    InferenceOptimizer,
    MemoryOptimizer,
    SamplingOptimizer,
    CacheOptimizer,
    BatchOptimizer,
)
from .benchmark import (
    ModelBenchmark,
    InferenceBenchmark,
    QualityBenchmark,
    ScalingBenchmark,
    BenchmarkReporter,
)

__version__ = "1.0.0"

__all__ = [
    # Analysis
    "ArchitectureAnalyzer",
    "AttentionAnalyzer",
    "CodebookAnalyzer",
    "ConversationAnalyzer",
    "TokenizerAnalyzer",
    # Optimization
    "InferenceOptimizer",
    "MemoryOptimizer",
    "SamplingOptimizer",
    "CacheOptimizer",
    "BatchOptimizer",
    # Benchmark
    "ModelBenchmark",
    "InferenceBenchmark",
    "QualityBenchmark",
    "ScalingBenchmark",
    "BenchmarkReporter",
]
