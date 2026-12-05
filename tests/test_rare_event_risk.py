import math
import unittest
from lumen.rare_event_risk import upper, slot_risk

class RareEventRiskTests(unittest.TestCase):
    def test_zero(self):
        self.assertAlmostEqual(upper(1000,0,.5), -math.expm1(-math.log(2)/1000))
    def test_all(self):
        self.assertEqual(upper(3,3),1)
    def test_inverse(self):
        self.assertAlmostEqual(upper(2,1,.5), math.sqrt(.5))
    def test_invalid(self):
        with self.assertRaises(ValueError):
            upper(0,0)
    def test_slot_not_object(self):
        r=slot_risk([(0,),(1,),(1,)], [3,1,0,3])
        self.assertEqual((r["n"],r["events"]),(4,2))
        self.assertFalse(r["real_world_validated"])
    def test_limits(self):
        for m in range(11):
            self.assertLessEqual(upper(10,m,.5),upper(10,m,.95))
            self.assertLessEqual(upper(10,m,.95),upper(10,m,.99))
