"""Unit tests for graph-rag-community-summarizer."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from graph_rag_community_summarizer import GraphRagError, Triple, summarize_graph
from graph_rag_community_summarizer.cli import main as cli_main


class TestGraphRagCommunitySummarizer(unittest.TestCase):
    def test_detects_two_disconnected_communities_and_hubs(self) -> None:
        triples = [
            Triple("HubA", "links", "A1", weight=2.0),
            Triple("HubA", "links", "A2", weight=2.0),
            Triple("HubA", "links", "A3", weight=2.0),
            Triple("HubB", "links", "B1", weight=2.0),
            Triple("HubB", "links", "B2", weight=2.0),
        ]
        rep = summarize_graph(triples)
        self.assertEqual(rep.node_count, 7)
        self.assertEqual(rep.community_count, 2)
        self.assertEqual(rep.communities[0].hub_entities[0].entity, "HubA")
        self.assertEqual(rep.communities[1].hub_entities[0].entity, "HubB")

    def test_tracks_bridge_edges_across_weakly_linked_clusters(self) -> None:
        triples = [
            Triple("CoreA", "calls", "ModA1", weight=3.0),
            Triple("CoreA", "calls", "ModA2", weight=3.0),
            Triple("ModA1", "uses", "ModA2", weight=3.0),
            Triple("CoreB", "calls", "ModB1", weight=3.0),
            Triple("CoreB", "calls", "ModB2", weight=3.0),
            Triple("ModB1", "uses", "ModB2", weight=3.0),
            Triple("CoreA", "notifies", "CoreB", weight=0.2),
        ]
        rep = summarize_graph(triples)
        self.assertEqual(rep.community_count, 2)
        self.assertEqual(rep.communities[0].bridge_triple_count, 1)

    def test_accepts_tuple_triples_and_computes_centrality(self) -> None:
        rep = summarize_graph([("S", "rel", "O1"), ("S", "rel", "O2"), ("S", "rel", "O3")])
        top_hub = rep.communities[0].hub_entities[0]
        self.assertEqual(top_hub.entity, "S")
        self.assertAlmostEqual(top_hub.normalized_centrality, 1.0)

    def test_handles_self_loops_and_global_summary(self) -> None:
        rep = summarize_graph([Triple("Cache", "invalidates", "Cache", weight=1.5), Triple("API", "uses", "Cache")])
        self.assertEqual(rep.node_count, 2)
        self.assertIn("communities", rep.global_summary)

    def test_rejects_empty_or_invalid_triples(self) -> None:
        with self.assertRaises(GraphRagError):
            summarize_graph([])
        with self.assertRaises(GraphRagError):
            Triple("", "rel", "obj")
        with self.assertRaises(GraphRagError):
            Triple("s", "rel", "o", weight=0)

    def test_cli_demo_and_input_file(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["--demo"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertTrue(data["demo"])
        self.assertGreaterEqual(data["report"]["community_count"], 2)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "triples.json"
            p.write_text(
                json.dumps([
                    {"subject": "API", "relation": "reads", "object": "Cache"},
                    {"subject": "API", "relation": "reads", "object": "DB"},
                ]),
                encoding="utf-8",
            )
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = cli_main(["--input", str(p)])
            self.assertEqual(rc2, 0)
            out = json.loads(buf2.getvalue())
            self.assertEqual(out["node_count"], 3)
