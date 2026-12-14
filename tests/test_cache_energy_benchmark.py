import unittest
from lumen.cache_energy_benchmark import integrate

class EnergyIntegrationTests(unittest.TestCase):
    def test_constant_power(self):
        self.assertAlmostEqual(integrate([(0,50),(1,50),(2,50),(3,50)],.25,2.75,1),125.)
    def test_linear_interpolation(self):
        self.assertAlmostEqual(integrate([(0,0),(2,20),(4,40)],1,3,2),40.)
    def test_missing_coverage(self):
        with self.assertRaises(ValueError): integrate([(0,50),(1,50)],0,2,1)
    def test_missing_samples(self):
        with self.assertRaises(ValueError): integrate([(0,50),(3,50)],.5,2.5,1)
    def test_zero_energy(self):
        with self.assertRaises(ValueError): integrate([(0,0),(1,0)],0,1,1)

if __name__=='__main__': unittest.main()
