"""CPU tests for marker scoring; run with PYTHONPATH=src python -m unittest discover -s tests."""

import unittest

from siftkv.models.apc_scoring import score_marker_prefixes


class MarkerScoringTests(unittest.TestCase):
    def test_restores_candidate_order_and_reuses_shared_history(self):
        parent = (10, 20)
        left = (10, 20, 30)
        right = (10, 20, 40)
        requests = []

        def encode(prefixes):
            requests.extend(prefixes)
            return [sum(prefix) / 100 for prefix in prefixes]

        ledger = {}
        scores, stats = score_marker_prefixes(
            [[[parent, left], [parent, right]], [], [[]]], ledger, encode
        )
        self.assertEqual(scores, [[[0.3, 0.6], [0.3, 0.7]], [], [[]]])
        self.assertEqual(requests, [parent, left, right])
        self.assertEqual(stats["apc_markers_requested"], 4)
        self.assertEqual(stats["apc_ledger_hits"], 1)

        requests.clear()
        scores, stats = score_marker_prefixes(
            [[[parent, right], [parent, left]]], ledger, encode
        )
        self.assertEqual(scores, [[[0.3, 0.7], [0.3, 0.6]]])
        self.assertEqual(requests, [])
        self.assertEqual(stats["apc_ledger_hits"], 4)
        self.assertEqual(stats["apc_request_token_work"], 0)

    def test_batches_respect_both_limits(self):
        prefixes = [(1,), (2, 2), (3, 3, 3), (4,), (5,)]
        batches = []

        def encode(batch):
            batches.append(list(batch))
            return [prefix[0] for prefix in batch]

        scores, stats = score_marker_prefixes(
            [[prefixes]], {}, encode, batch_size=2, token_budget=4
        )
        self.assertEqual(scores, [[[1.0, 2.0, 3.0, 4.0, 5.0]]])
        self.assertEqual(batches, [prefixes[:2], prefixes[2:4], prefixes[4:]])
        self.assertEqual(stats["apc_request_token_work"], 8)

    def test_fresh_ledger_recomputes_reference_scores(self):
        requests = []

        def encode(batch):
            requests.extend(batch)
            return [0.75] * len(batch)

        scores, stats = score_marker_prefixes([[[(1, 2)]]], {}, encode)
        self.assertEqual(scores, [[[0.75]]])
        self.assertEqual(requests, [(1, 2)])
        self.assertEqual(stats["apc_ledger_hits"], 0)

    def test_rejects_incomplete_results_without_caching_them(self):
        ledger = {}
        with self.assertRaisesRegex(RuntimeError, "request count"):
            score_marker_prefixes([[[(1,), (2,)]]], ledger, lambda _: [0.5])
        self.assertEqual(ledger, {})

    def test_empty_trajectories_do_not_call_engine(self):
        def encode(_):
            self.fail("empty trajectories must not issue requests")

        scores, stats = score_marker_prefixes([[], [[]]], {}, encode)
        self.assertEqual(scores, [[], [[]]])
        self.assertEqual(stats["apc_markers_requested"], 0)


if __name__ == "__main__":
    unittest.main()
