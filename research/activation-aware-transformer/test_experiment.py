import unittest
import numpy as np
from experiment import schedule, verify, lanczos

class Tests(unittest.TestCase):
    def test_derivatives_and_spectrum(self):
        self.assertEqual(len(verify()),9)
    def test_controller(self):
        self.assertAlmostEqual(schedule('spectral',8,0,0),.175)
        self.assertAlmostEqual(schedule('joint',8,.2,1),.175/1.6)
        self.assertAlmostEqual(schedule('joint',8,0,0),.175)
    def test_negative_eigenvalues(self):
        A=np.diag([-20.,-3.,2.])
        hi,lo,_,_=lanczos(lambda v:A@v,np.ones(3),3)
        self.assertAlmostEqual(hi,2)
        self.assertAlmostEqual(lo,-20)
if __name__=='__main__': unittest.main()
