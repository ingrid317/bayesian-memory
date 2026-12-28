import unittest
import run


class PairTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = run.read(run.ROOT / "reconstructed_conversations.json")["conversations"]
        cls.conv = next(r for r in source if r["conversation_index"] == 52)
        cls.items = run.read(run.HERE / "pilot_labels.json")["52"]
        cls.records = [r for r,p in run.prepare(cls.conv, cls.items)]

    def test_multiple_and_no_future(self):
        pairs = [(r,p) for r,p in run.prepare(self.conv,self.items) if r["user_utterance_id"] == 14]
        self.assertEqual(len(pairs),2)
        for r,p in pairs:
            self.assertEqual(len(p["conversation_context"]),14)
            self.assertEqual(p["masked_sentence"].count("[MASK]"),1)
            self.assertNotIn("intended_expression",p)
            self.assertNotIn("observed_expression",p)

    def test_reverse(self):
        item = self.items[1]
        a = next(run.prepare(self.conv,[item]))[0]
        b = next(run.prepare(self.conv,[dict(item,candidates=item["candidates"][::-1])]))[0]
        self.assertEqual(a["pair_id"],b["pair_id"])
        self.assertNotEqual(a["intended_expression"],b["intended_expression"])
        self.assertEqual(len(run.history([a,b])),2)

    def test_exclusion(self):
        t = next(r for r in self.records if r["user_utterance_id"] == 14 and r["is_error"])
        self.assertFalse(run.history(self.records,t))
        self.assertFalse(run.history([dict(t,evidence_position=t["turn_position"])],t,True))
        self.assertFalse(run.history([dict(t,is_error=None)]))
        prior = {t["example_id"]:dict.fromkeys(t["candidate_expressions"],.5)}
        result = next(run.score(self.records,prior,True))
        self.assertEqual(sorted(d["error_count"] for d in result["directions"]),[0,1])
        self.assertAlmostEqual(result["used_wrong_score"],(2/6)/(2/6+.8))

    def test_invalid(self):
        item = self.items[0]
        with self.assertRaises(ValueError):
            list(run.prepare(self.conv,[item,item]))
        with self.assertRaises(ValueError):
            list(run.prepare(self.conv,[dict(item,agent_quote="not a real quote")]))


if __name__ == "__main__":
    unittest.main()
