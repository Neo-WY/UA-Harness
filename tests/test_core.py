import unittest
import random
from ua_harness.belief import Belief
from ua_harness.program import Program, propagate, compile_question
from ua_harness.calibration import ResidualModel
from ua_harness.control import Action, utility
from ua_harness.harness import Harness, Config
from ua_harness.cli import RecordedTool
from ua_harness.evaluation import evaluate

class CoreTests(unittest.TestCase):
    def setUp(self):
        self.b = Belief([{"dog.start":1.,"horn.start":2.},{"dog.start":3.,"horn.start":2.}])
        self.p = [Program("ARGMIN",("dog.start","horn.start"))]
        self.a = Action("crop","dog.start","detector:crop:raw",1,ResidualModel(0,.3))

    def test_propagation(self):
        self.assertEqual(propagate(self.p,self.b),{"dog.start":.5,"horn.start":.5})

    def test_update_and_deduplicate(self):
        posterior = self.b.update(self.a,1.)
        self.assertGreater(posterior.weights[0],.99)
        self.assertIs(posterior.update(self.a,3.),posterior)
        self.assertEqual(self.b.weights,[.5,.5])

    def test_shared_particles(self):
        b=Belief([{"a":1,"b":2},{"a":10,"b":11}])
        self.assertEqual(propagate([Program("BEFORE",("a","b"))],b),{"true":1.})

    def test_program_mixture(self):
        ps=[Program("ARGMIN",("dog.start","horn.start"),.75),Program("ARGMAX",("dog.start","horn.start"),.25)]
        self.assertEqual(propagate(ps,Belief([self.b.particles[0]])),{"dog.start":.75,"horn.start":.25})

    def test_compiler(self):
        self.assertEqual(compile_question("COUNT(dog.count)")[0].op,"COUNT")
        self.assertEqual(compile_question("why is music tense?"),[])
        self.assertEqual(compile_question("__import__('os')"),[])

    def test_irrelevant_action(self):
        a=Action("tempo","tempo","tempo",1,ResidualModel(0,1))
        self.assertEqual(utility(a,self.p,self.b,random.Random(1),16,.02),float('-inf'))

    def test_budget(self):
        result=Harness(RecordedTool({}),Config(budget=0)).run("","",self.p,self.b,[self.a])
        self.assertEqual(result.stop_reason,"budget")
        self.assertEqual(result.spent,0)

    def test_fallback(self):
        result=Harness(RecordedTool({})).run("","",[],self.b,[])
        self.assertTrue(result.abstained)
        self.assertEqual(result.distribution,{})

    def test_calibration_sign(self):
        model=ResidualModel.fit([2,3,4],[1,2,3],2)
        self.assertEqual(model.bias,1)
        self.assertGreater(model.log_likelihood(3,2),model.log_likelihood(3,3))

    def test_metrics(self):
        result=evaluate([{"a":1.},{"b":1.}],["a","b"])
        self.assertEqual(result["accuracy"],1)
        self.assertEqual(result["brier"],0)

    def test_invalid(self):
        with self.assertRaises(ValueError): Belief([{"x":1}],[-1])
        with self.assertRaises(ValueError): ResidualModel(0,0)
        with self.assertRaises(ValueError): Config(budget=-1)

if __name__ == "__main__": unittest.main()
