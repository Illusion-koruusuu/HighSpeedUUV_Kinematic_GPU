import unittest

from training.evaluate import paired_outcomes


class PairedOutcomeTests(unittest.TestCase):
    def test_counts_opposing_changes_even_when_totals_are_unchanged(self):
        success = {"target_speed_knots": 10., "seed": 17, "success": 1, "collision": 0}
        collision = {**success, "success": 0, "collision": 1}
        unchanged = {**success, "target_speed_knots": 15.}
        result = paired_outcomes([
            (success, collision),
            ({**collision, "seed": 18}, {**success, "seed": 18}),
            (unchanged, unchanged),
        ])
        self.assertEqual(result[0], {
            "target_speed_knots": 10., "episodes": 2, "gained_successes": 1,
            "lost_successes": 1, "new_collisions": 1, "avoided_collisions": 1,
        })
        self.assertEqual(result[1]["new_collisions"], 0)
        self.assertEqual(result[1]["episodes"], 1)

    def test_rejects_unpaired_results(self):
        row = {"target_speed_knots": 10., "seed": 17, "success": 0, "collision": 0}
        with self.assertRaisesRegex(ValueError, "same speed and seed"):
            paired_outcomes([(row, {**row, "seed": 18})])
