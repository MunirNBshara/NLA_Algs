
import torch
import time
from lu import lu

eps = torch.finfo(torch.float64).eps
print("relative to 1 machine precision ", eps)

n = 10
A = torch.rand((n,n),dtype=torch.float64)
# A = torch.tensor([[0,0,1],[1,0,0],[0,1,0]], dtype=torch.float64)

start = time.perf_counter()
P_test,LU_test,Q_test = lu(A.clone(), "Row-Pivoting")
end = time.perf_counter()
print(f"Mine Time taken: {end - start} seconds")

start = time.perf_counter()
P,L,U = torch.linalg.lu(A.clone())
end = time.perf_counter()
print(f"Pytorch Time taken: {end - start} seconds")

U_test = torch.triu(LU_test)
L_test = torch.tril(LU_test,diagonal=-1) + torch.eye(n,dtype=torch.float64)

# print(f"{P_test}")
# print(f"{Q_test}")
# print("\nPermutation Correctness=",P - P_test.T)
# print("\nU_test=",U_test)
# print("\nL_test=",L_test)

delta_LU = A - P@L@U
delta_LU_test = A - P_test.T@L_test@U_test@Q_test

upper_bound = n*eps
print("precision known upperbound", upper_bound)
print("checking torch reconstruction is machine accurate", torch.all(delta_LU < upper_bound))
print("checking my reconstruction is machine accurate", torch.all(delta_LU_test < upper_bound))
print("""Note for LU decomposition growth in L can be bounded using pivoting unlike growth in U 
      this test thus means almost nothing except that in the average case it should pass\n""")

print(f"max difference torch {torch.max(delta_LU)}")
print(f"max difference mine {torch.max(delta_LU_test)}")

