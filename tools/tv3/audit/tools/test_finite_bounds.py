import math,unittest
from fractions import Fraction
from finite_bounds import upper_count,summarize

def brute(N,n,k):
    def cdf(K):
        return sum(Fraction(math.comb(K,x)*math.comb(N-K,n-x),math.comb(N,n))
                   for x in range(k+1) if x<=K and 0<=n-x<=N-K)
    return max(K for K in range(k,N-n+k+1) if cdf(K)>=Fraction(1,40))
class Tests(unittest.TestCase):
    def test_exhaustive(self):
        for N in range(1,19):
            for n in range(1,N+1):
                for k in range(n+1): self.assertEqual(upper_count(N,n,k),brute(N,n,k))
    def test_threshold_equality(self):
        self.assertEqual(upper_count(40,1,0),39)
    def test_census(self):
        for k in range(11): self.assertEqual(upper_count(10,10,k),k)
    def test_zero(self):
        self.assertEqual(upper_count(100,50,0),brute(100,50,0))
        self.assertGreater(upper_count(10000,500,0),0)
    def test_uncertain(self):
        x=summarize({0:(900,50,0,50),1:(100,20,0,20)})
        self.assertEqual(x["upper_95_simultaneous"],1)
        self.assertEqual(x["weighted_sample_interval"],[0,1])
    def test_uneven(self):
        x=summarize({0:(1000,1000,40,0),1:(10,10,10,0)})
        self.assertAlmostEqual(x["upper_95_simultaneous"],50/1010)
        self.assertTrue(x["under_5_percent"])
if __name__=="__main__":unittest.main()
