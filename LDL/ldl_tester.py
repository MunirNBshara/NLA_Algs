
import torch
import time
from ldl import ldl




eps = torch.finfo(torch.float64).eps
print("relative to 1 machine precision ", eps)

n = 10
A = torch.rand((n,n), dtype=torch.float64) - 0.5*torch.eye(n,dtype=torch.float64) # ensures PD
# ensures Symmetry
A = A.T @ A


assert torch.all(A == A.T)

start = time.perf_counter()
P_test, D_test, ALt_test = ldl(A.clone(), "Pivoting")
end = time.perf_counter()
print(f"Mine Time taken: {end - start} seconds")


start = time.perf_counter()
LD, pivots = torch.linalg.ldl_factor(A.clone()) 
end = time.perf_counter()
print(f"Torch Time taken: {end - start} seconds")

Lt_test = torch.triu(ALt_test, diagonal=1) + torch.eye(n, dtype=torch.float64)


delta_LDL_test = A - P_test.T @ Lt_test.T @ D_test @ Lt_test @ P_test

upper_bound = n*eps
print("precision known upperbound", upper_bound)
print("checking my reconstruction is machine accurate", torch.all(delta_LDL_test < upper_bound))

print(f"max difference mine {torch.max(delta_LDL_test)}")
