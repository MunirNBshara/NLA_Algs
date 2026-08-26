
import torch
import time
from cholesky import cholesky


eps = torch.finfo(torch.float64).eps
print("relative to 1 machine precision ", eps)

n = 15 
A = torch.rand((n,n), dtype=torch.float64) # + torch.eye(n,dtype=torch.float64) # ensures PD
# ensures Symmetry
A = A.T @ A
A[n-4:n-2,:] = 0
A[:,n-4:n-2] = 0


start = time.perf_counter()
P_test, ALt_test = cholesky(A.clone(), "PSD-Pivoting")
end = time.perf_counter()
print(f"Mine Time taken: {end - start} seconds")

start = time.perf_counter()
# L = torch.linalg.cholesky(A.clone()) 
end = time.perf_counter()
print(f"Torch Time taken: {end - start} seconds")

Lt_test = torch.triu(ALt_test)


# delta_Cholesky = A - L@L.T
delta_Cholesky_test = A - P_test.T @ Lt_test.T @ Lt_test @ P_test

upper_bound = n*eps
print("precision known upperbound", upper_bound)
# print("checking torch reconstruction is machine accurate", torch.all(delta_Cholesky < upper_bound))
print("checking my reconstruction is machine accurate", torch.all(delta_Cholesky_test < upper_bound))
print("""Note some tests consider PSD matrices which will end after dim <rank due to 0 pivots
        unless chosen to use diagonal pivots""")

# print(f"max difference torch {torch.max(delta_Cholesky)}")
print(f"max difference mine {torch.max(delta_Cholesky_test)}")

