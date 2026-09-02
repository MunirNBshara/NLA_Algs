
import torch
from eig_solver.eig import (power_iter, 
                            eig_vals_power_iter,
                            eig_vals_orthogonal_iteration,
                            hessenberg,
                            eig_vals_qr_iteration,
                            eig_vals_qr_iteration_implicit)
import time

n = 5 
A = torch.rand((n,n), dtype=torch.float64) 
start = time.perf_counter()
eig_vals_torch = torch.linalg.eigvals(A)
end = time.perf_counter()
# print(f"Torch {end-start} seconds")

start = time.perf_counter()
eig_vals_qr_implicit = eig_vals_qr_iteration_implicit(A.clone())
end = time.perf_counter()
# print(f"{end-start} seconds")
# eig_vals_qr = eig_vals_qr_iteration(A, shifted=True)
# eig_vals_mine = eig_vals_power_iter(A)
# eig_vals_ortho, Q_new, T, blocks= eig_vals_orthogonal_iteration(A)

# print(f"{eig_vals_ortho=}")
# print(f"{eig_vals_qr=}")
from scipy.optimize import linear_sum_assignment

distances = torch.abs(
    eig_vals_qr_implicit[:, None]
    - eig_vals_torch[None, :]
)

rows, cols = linear_sum_assignment(
    distances.detach().cpu().numpy()
)

matched_errors = distances[
    torch.as_tensor(rows, device=distances.device),
    torch.as_tensor(cols, device=distances.device),
]

# print("mean error:", matched_errors.mean())
# print("max error:", matched_errors.max())
if matched_errors.max() > 1e-6:
    print(f"{eig_vals_qr_implicit}")

# print(f"{eig_vals_torch}")
# print(f"{eig_vals_qr_implicit=}")
# print(f"{eig_vals_torch=}")
# print(f"{eig_vals_mine=}")



