import torch

from qr import qr

eps = torch.finfo(torch.float64).eps
print("relative to 1 machine precision ", torch.finfo(torch.float64).eps)
n = 100 
A = torch.rand((n,n), dtype=torch.float64)
Q_test, R_test = qr(A.clone(), "Classical-Gram-Schmidt")
Q, R = torch.linalg.qr(A.clone())

delta_QR = A - Q@R
delta_QR_test = A - Q_test@R_test

upper_bound = n*eps
print("precision known upperbound", upper_bound)
print("checking torch reconstruction is machine accurate", torch.all(delta_QR < upper_bound))
print("checking my reconstruction is machine accurate", torch.all(delta_QR_test < upper_bound))


print(f"max difference torch {torch.max(delta_QR)}")
print(f"max difference mine {torch.max(delta_QR_test)}")

