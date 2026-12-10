"""Regression checks for numbering, missing equations and malformed expressions."""
from pathlib import Path
import tempfile,unittest
import numpy as np
from equation_tools import parse_and_prepare_equations,create_learned_model
class Numbering(unittest.TestCase):
 def check_file(self,text,expected=None):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'eq.txt';p.write_text(text,encoding='utf-8')
   if expected is None:
    with self.assertRaises(ValueError):parse_and_prepare_equations(p,2)
   else:np.testing.assert_array_equal(create_learned_model(parse_and_prepare_equations(p,2))(0,np.array([1.,2.])),expected)
 def test_formats(self):
  for text in ['dx1/dt=x2\ndx2/dt=-x1','dx(1)/dt=x(2)\ndx(2)/dt=-x(1)','dx0/dt=x[1]\ndx1/dt=-x[0]','u0_t=u1\nu1_t=-u0','x1_t=x2\nx2_t=-x1']:
   with self.subTest(text=text):self.check_file(text,[2.,-1.])
 def test_failures(self):
  for text in ['dx1/dt=x1','dx1/dt=x1\ndx1/dt=x2','dx1/dt=x1\ndx3/dt=x2','dx1/dt=x0\ndx2/dt=x1','dx1/dt=typo(x1)\ndx2/dt=x2','dx1/dt=x1+\ndx2/dt=x2','dx1/dt=x[-1]\ndx2/dt=x1','dx1/dt=x\ndx2/dt=x1','dx1/dt=sin\ndx2/dt=x1','dx1/dt=sin(x1,x2)\ndx2/dt=x1']:
   with self.subTest(text=text):self.check_file(text)
 def test_explicit_zero(self):self.check_file('dx1/dt=0\ndx2/dt=0',[0.,0.])
if __name__=='__main__':unittest.main()
