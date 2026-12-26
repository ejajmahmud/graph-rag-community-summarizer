"""Build entity-relation graphs, detect communities via LPA, and rank hub summaries."""
from .core import (
    CommunitySummary,
    EntityScore,
    GraphRagError,
    GraphSummaryReport,
    Triple,
    summarize_graph,
)

__version__ = "0.1.0"
__all__ = [
    "CommunitySummary",
    "EntityScore",
    "GraphRagError",
    "GraphSummaryReport",
    "Triple",
    "summarize_graph",
]
