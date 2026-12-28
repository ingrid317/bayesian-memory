import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from memory import retrieve, update_graph


ROOT = Path(__file__).resolve().parents[1]
CONTROLS = ROOT / "conversation_analysis" / "phrase_pair_observations.json"
SYNTHETIC = ROOT / "tests" / "fixtures" / "synthetic_phrase_pair_observations.json"


class MemoryTests(unittest.TestCase):
    def test_wildfeedback_negative_controls(self):
        observations = json.loads(CONTROLS.read_text(encoding="utf-8"))
        self.assertEqual(len(observations), 3)
        graph = {}
        self.assertEqual(update_graph(graph, observations), 0)
        self.assertEqual(graph, {})

    def test_scores_ranking_and_observation_provenance(self):
        observations = json.loads(SYNTHETIC.read_text(encoding="utf-8"))
        graph = {}
        self.assertEqual(update_graph(graph, observations), 3)
        result = retrieve(graph, "discuss")
        self.assertEqual(result["used_wrong_score"], 3)
        self.assertEqual(
            [(edge["from_expression"], edge["to_expression"], edge["used_wrong_score"])
             for edge in result["corrections"]],
            [("discuss", "negotiate", 2), ("discuss", "debate", 1)],
        )
        self.assertEqual(result["corrections"][0]["observations"], {
            "synthetic-1": observations[0],
            "synthetic-2": observations[1],
        })
        self.assertEqual(result["corrections"][1]["observations"], {
            "synthetic-3": observations[3],
        })

    def test_unseen_expression_and_reverse_direction(self):
        graph = {}
        update_graph(graph, json.loads(SYNTHETIC.read_text(encoding="utf-8")))
        for expression in ("unseen", "negotiate"):
            with self.subTest(expression=expression):
                self.assertEqual(retrieve(graph, expression), {
                    "expression": expression, "used_wrong_score": 0, "corrections": [],
                })

    def test_persistence_across_processes_and_replay(self):
        with TemporaryDirectory() as directory:
            memory_path = Path(directory) / "memory.json"
            command = [sys.executable, "-B", str(ROOT / "memory.py"), "--memory", str(memory_path)]

            def run(*arguments):
                output = subprocess.check_output([*command, *map(str, arguments)], text=True)
                return json.loads(output)

            self.assertEqual(run("update", CONTROLS), {"added_observations": 0})
            self.assertEqual(json.loads(memory_path.read_text(encoding="utf-8")), {"test_user": {}})
            self.assertEqual(run("update", SYNTHETIC), {"added_observations": 3})
            self.assertEqual(run("update", SYNTHETIC), {"added_observations": 0})
            result = run("retrieve", "discuss")
            self.assertEqual(result["used_wrong_score"], 3)
            self.assertEqual(
                [(edge["to_expression"], edge["used_wrong_score"]) for edge in result["corrections"]],
                [("negotiate", 2), ("debate", 1)],
            )
