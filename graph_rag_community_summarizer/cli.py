"""CLI entrypoint for graph-rag-community-summarizer."""
import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from .core import GraphRagError, summarize_graph


def _demo_triples() -> List[dict]:
    return [
        {"subject": "AuthGateway", "relation": "validates", "object": "JWTToken", "weight": 2.0},
        {"subject": "JWTToken", "relation": "signed_with", "object": "JWKSRotator", "weight": 1.8},
        {"subject": "AuthGateway", "relation": "queries", "object": "SessionStore", "weight": 1.6},
        {"subject": "OrderEngine", "relation": "charges", "object": "PaymentAdapter", "weight": 2.2},
        {"subject": "OrderEngine", "relation": "persists", "object": "LedgerDB", "weight": 1.8},
        {"subject": "PaymentAdapter", "relation": "emits", "object": "WebhookQueue", "weight": 1.5},
        {"subject": "AuthGateway", "relation": "authorizes", "object": "OrderEngine", "weight": 0.4},
    ]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="graph-rag-community-summarizer",
        description="Detect graph communities via LPA and generate hub-ranked GraphRAG summaries.",
    )
    parser.add_argument("--demo", action="store_true", help="Run built-in GraphRAG community demo")
    parser.add_argument("--input", type=str, help="Path to JSON file containing triples")
    parser.add_argument("--max-iterations", type=int, default=25, help="Max label propagation iterations")
    args = parser.parse_args(argv)

    try:
        triples = _demo_triples() if args.demo else None
        if not args.demo:
            if not args.input:
                parser.error("Provide --input <file.json> or --demo")
            raw = json.loads(Path(args.input).read_text(encoding="utf-8"))
            triples = raw.get("triples", raw) if isinstance(raw, dict) else raw

        report = summarize_graph(triples, max_iterations=args.max_iterations)
        out = report.to_dict()
        if args.demo:
            out = {"demo": True, "report": out}
        print(json.dumps(out, indent=2))
        return 0
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError, GraphRagError) as exc:
        print(json.dumps({"error": str(exc)}, indent=2), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
