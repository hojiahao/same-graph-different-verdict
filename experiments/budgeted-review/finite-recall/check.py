"""Enumerate small finite queues to verify the exact design calculation."""
from fractions import Fraction
from itertools import combinations
from random import Random
from policy import choose_reviews, risk_bound, relative_requirement

checks=0
for m in range(1,9):
 for k in range(m+1):
  draws=list(combinations(range(m),k))
  for eta in (Fraction(1,2),Fraction(9,10),Fraction(3,4),Fraction(1)):
   worst=Fraction(0)
   for t in range(m+1):
    bad=sum(sum(i<t for i in sample)>(1-eta)*t for sample in draws)
    worst=max(worst,Fraction(bad,len(draws)))
   assert worst==risk_bound(m,k,eta), (m,k,eta,worst,risk_bound(m,k,eta))
   checks+=1
assert relative_requirement('.8','.9')==Fraction(8,9)
for lower in (None,'.79'):
 try:relative_requirement('.8',lower)
 except ValueError: pass
 else:raise AssertionError("Unsupported floor accepted")
for n in [0,19,20,99,100,1000,9999]:
 picked,pool,risk=choose_reviews(list(range(n)),Random(11))
 assert len(picked)<=n//20 and risk<=Fraction(1,20) and set(picked)<=set(pool)
 if len(picked)<min(n//20,len(pool)):assert risk_bound(len(pool),len(picked)+1,'.9')>Fraction(1,20)
print(f'{checks} exact enumeration cases passed; budget, maximality and absolute-goal checks passed.')
