"""Unit tests for FastAPI Causal Wave Dynamics Visualizer."""

import unittest
from fastapi.testclient import TestClient
from web.app import app


class TestWebApp(unittest.TestCase):
    """Test suite for FastAPI endpoints."""

    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_index_page(self):
        """Verify HTML dashboard renders."""
        res = self.client.get("/")
        self.assertEqual(res.status_code, 200)
        self.assertIn("Causal Graph ODE RAG", res.text)
        self.assertIn("Wave Dynamics", res.text)

    def test_metadata_endpoint(self):
        """Verify graph metadata and query list."""
        res = self.client.get("/api/metadata")
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertGreater(data["num_nodes"], 100)
        self.assertGreater(data["num_edges"], 100)
        self.assertEqual(len(data["queries"]), 16)
        self.assertIn("C-01", [q["sample_id"] for q in data["queries"]])

    def test_graph_endpoint(self):
        """Verify Cytoscape graph serialization."""
        res = self.client.get("/api/graph?query_id=C-01&subgraph_only=true")
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertIn("nodes", data)
        self.assertIn("edges", data)
        self.assertGreater(len(data["nodes"]), 0)
        self.assertGreater(len(data["edges"]), 0)

        # Full graph
        res_full = self.client.get("/api/graph?subgraph_only=false")
        self.assertEqual(res_full.status_code, 200)
        self.assertEqual(len(res_full.json()["nodes"]), 209)

    def test_simulate_endpoint(self):
        """Verify continuous diffusion ODE simulation endpoint."""
        payload = {
            "query_id": "C-01",
            "method": "linear_ode",
            "kappa": 1.4,
            "t_max": 4.0,
            "steps": 25,
            "top_k": 5,
        }
        res = self.client.post("/api/simulate", json=payload)
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["status"], "success")
        self.assertEqual(data["steps"], 25)
        self.assertIn("node_trajectories", data)
        self.assertIn("edge_flows", data)
        self.assertIn("top_ranked_nodes", data)
        self.assertLess(data["max_conservation_error"], 1e-6)

    def test_node_details_endpoint(self):
        """Verify entity detail inspection endpoint."""
        res = self.client.get("/api/node/Attention%20mechanisms")
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["node_name"], "Attention mechanisms")
        self.assertIn("causes", data)
        self.assertIn("effects", data)
        self.assertIn("matching_chunks", data)


if __name__ == "__main__":
    unittest.main()
