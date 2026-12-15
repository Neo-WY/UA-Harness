"""Regression cases discovered during the requirements audit."""
import math
import random
import unittest
from ua_harness.belief import Belief
from ua_harness.calibration import ResidualModel
from ua_harness.control import Action, utility
from ua_harness.program import Program, compile_question, propagate
from ua_harness.evaluation import evaluate
from ua_harness.harness import Harness, Config
from ua_harness.cli import RecordedTool

class ReviewTests(unittest.TestCase):
    def test_json_family_roundtrip(self):
        belief = Belief([{"x":0}, {"x":1}], families=["initial"])
        action = Action("new", "x", "new", 1, ResidualModel(0,1))
        self.assertEqual(belief.update(action,0).families, frozenset({"initial","new"}))

    def test_large_finite_weights(self):
        belief = Belief([{"x":0}, {"x":1}], [1e308, 1e308])
        self.assertAlmostEqual(sum(belief.weights), 1)

    def test_invalid_dsl_falls_back(self):
        for question in ["UNKNOWN(x)", "BEFORE(x)", "ARGMIN(x, )"]:
            self.assertEqual(compile_question(question), [])

    def test_zero_probability_program_not_executed(self):
        result = propagate([Program("COUNT",("x",)), Program("COUNT",("missing",),0)], Belief([{"x":1}]))
        self.assertEqual(result, {"1":1})

    def test_indirect_evidence_is_valuable(self):
        belief = Belief([{"x":0,"proxy":0},{"x":1,"proxy":1}])
        action = Action("proxy", "proxy", "proxy", 1, ResidualModel(0,.01))
        value = utility(action,[Program("COUNT",("x",))],belief,random.Random(1),32,.01)
        self.assertGreater(value, .6)

    def test_equal_confidence_does_not_use_labels_to_rank(self):
        report = evaluate([{"a":.5,"b":.5},{"a":.5,"b":.5}], ["b","a"])
        self.assertEqual(report["risk_coverage"][0]["risk"],1)

    def test_invalid_time_interval(self):
        with self.assertRaises(ValueError):
            Program("DURATION",("s","e")).execute({"s":2,"e":1})

    def test_nonfinite_calibration_data(self):
        with self.assertRaises(ValueError):
            ResidualModel.fit([1,float("inf")],[0,1],1)

    def test_bayes_matches_analytic_two_state_posterior(self):
        belief = Belief([{"x":0},{"x":1}], [.25,.75])
        action = Action("measure", "x", "independent", 1, ResidualModel(0,1))
        posterior = belief.update(action, 0)
        expected = .25 / (.25 + .75 * math.exp(-.5))
        self.assertAlmostEqual(posterior.weights[0], expected, places=12)

    def test_eig_matches_perfect_binary_measurement(self):
        belief = Belief([{"x":0},{"x":1}], [.5,.5])
        action = Action("measure", "x", "independent", 1, ResidualModel(0,.001))
        result = utility(action,[Program("COUNT",("x",))],belief,random.Random(42),32,0)
        self.assertAlmostEqual(result,math.log(2),places=10)

    def test_failed_tool_is_charged_and_reported(self):
        belief = Belief([{"x":0},{"x":1}])
        action = Action("missing", "x", "new", 1, ResidualModel(0,.01))
        result = Harness(RecordedTool({})).run("","",[Program("COUNT",("x",))],belief,[action])
        self.assertEqual(result.stop_reason,"tool_error")
        self.assertEqual(result.spent,1)
        self.assertEqual(len(result.trace),1)

    def test_low_support_abstains(self):
        belief = Belief([{"x":0},{"x":1}], [.999,.001])
        result = Harness(RecordedTool({})).run("","",[Program("COUNT",("x",))],belief,[])
        self.assertTrue(result.abstained)
        self.assertIsNone(result.answer)

if __name__ == "__main__": unittest.main()
