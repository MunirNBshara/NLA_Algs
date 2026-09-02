
import torch
from QR.qr import (qr, 
                   givens_rotation,
                   householder_reflection,
                   ) 



'''
Computes eigenvalues of general square matrix
Inputs: 
    A: torch.Tensor - Matrix to be decomposed
    type: str("Naive") - algorithm for decomposition 
Returns: 
    [P, A, Q]: list[torch.Tensor] - Decomposed Matrix

Accepted type:
   "Power-Iteration", "Orthogonal-Iteration", "QR-Iteration", "QR-Iteration-Implicit"
'''

default_type = "Power-Iteration"
def eig_vals(A: torch.Tensor,
             type: str = default_type) -> list[torch.Tensor]:
    assert A.shape[0] == A.shape[1], "Only square matrices"
    
    if type == "Power-Iteration":
        eig_vals_power_iter(A)
    elif type == "Orthogonal-Iteration":
        eig_vals_orthogonal_iteration(A)
    elif type == "QR-Iteration":
        eig_vals_qr_iteration(A)
    elif type == "QR-Iteration-Implicit":
        eig_vals_qr_iteration_implicit(A)
    return [A]
    #return eig_vals, eig_vecs

'''
Computes all eigenvalues using power iteration + method of deflation
Complex values not included
Inputs:
    A: torch.Tensor - Matrix for eigenvalues to be found
Returns: 
    eig_vals: torch.Tensor
Algorithm:
    find the eigenvalue
    project out the projected eigen value
    repeat until done
    
'''
def eig_vals_power_iter(A: torch.Tensor) -> torch.Tensor:
    n,m = A.shape[-2], A.shape[-1]
    batch_size = A.shape[:-2]
    eig_vals = torch.zeros(n, dtype = A.dtype).expand(*batch_size, n)
    for i in range(n):
        eig_val, eig_vec_projected, converged = power_iter(A)
        if not converged:
            raise ValueError("Naive Power Iteration will not work for finding eigenvalues of this matrix")
        eig_vals[..., i] = eig_val
        A = A - torch.einsum("...i,...i->...",
                             eig_vec_projected, 
                             torch.einsum("...i,...ij->...j",
                                          eig_vec_projected,
                                          A)
                             ) 
    
    return eig_vals
'''
Computes single eigenvalue using power iteration.
If A has orthogonal eigenvectors(i.e. symmetric) then perfectly extracts eigenvalue.
Else dependent on spectral distribution. Complex values not included

Inputs:
    A: torch.Tensor - Matrix for eigenvalues to be found
Returns: 
    (eig_val, eig_vec, converged): tuple - the singular eigenvalue with its eigenvector
Algorithm:
'''
def power_iter(A: torch.Tensor, tol: float = 1e-6, maxiter: int = 10000) -> tuple: 
    m, n = A.shape[-2:]
    batch_size = A.shape[:-2]
    q = torch.rand(A.shape[-1], dtype=A.dtype).expand(*batch_size, n)
    q /= torch.sqrt(torch.einsum("...i,...i->...",q,q))
    curr_rayleigh_quotient = torch.einsum("...i,...i->...", 
                                          q, 
                                          torch.einsum("...ij,...j->...i",
                                                       A, q)) 
   
    z = torch.einsum("...ij,...j->...i", A, q)
    for _ in range(maxiter):
        curr_rayleigh_quotient = torch.einsum("...i,...i->...", q, z) 
        q = z / torch.sqrt(torch.einsum("...i,...i->...", z, z)) 
        z = torch.einsum("...ij,...j->...i", A, q)
        r = z - curr_rayleigh_quotient * q
        if torch.linalg.vector_norm(r) < tol:
            return curr_rayleigh_quotient, q, True
    return curr_rayleigh_quotient, q, False

'''
Inputs:
    A: torch.Tensor - Matrix for eigenvalues to be found
Returns:
    (eig_vals, schur_vectors): tuple - set of all eigenvectors found
Algorithm:
    Start with any matrix Q_0
    Q_1 R_1 = A Q_0
    And repeat until done, good metric subspace convergence I - Q_old @ Q_old.T projected on Q_new
'''
def eig_vals_orthogonal_iteration(A: torch.Tensor, tol: float = 1e-9, max_iter: int = 10000) -> tuple:
    Q_new, _ = qr(torch.rand_like(A))
    for _ in range(max_iter):
        Q_new, _ = qr(torch.einsum("...ij,...jk->...ik", A, Q_new))

    T = torch.einsum("...ij,...jk->...ik",
                     torch.einsum("...ji,...jk->...ik", Q_new, A),
                     Q_new)

    eigvals, blocks = schur_like_eigvals(T, tol)

    return eigvals, Q_new, T, blocks

'''
Non batching Takes ideally quasi-triangular matrix and spits out eigvals
Inputs:
    T: torch.Tensor - Quasi-triangular matrix
    tol: float - tolerance for detecting 2x2 block
Returns:
    eigenvalues, blocks: tuple - eigenvalues and their block delineations

Algorithm:
    Find the block delineations using diagonal heuristic.
    With those blocks obtain roots
'''
def schur_like_eigvals(T: torch.Tensor, tol: float = 1e-9) -> tuple:
    n = T.shape[-1]
    blocks = []

    start = 0
    for k in range(1, n):
        split = abs(T[k, k - 1]).item() <= tol * ( # Heuristic
            abs(T[k - 1, k - 1]).item() + abs(T[k, k]).item() + 1.0
        )
        if split:
            blocks.append((start, k))
            start = k
    blocks.append((start, n))

    eigvals = []
    for i0, i1 in blocks:
        size = i1 - i0

        if size == 1:
            lam = T[i0, i0]
            eigvals.append(torch.complex(lam, torch.zeros_like(lam)))

        elif size == 2:
            B = T[i0:i1, i0:i1]
            tr = B[0, 0] + B[1, 1]
            det = B[0, 0] * B[1, 1] - B[0, 1] * B[1, 0]
            disc = tr * tr - 4 * det

            root = torch.sqrt(torch.complex(disc, torch.zeros_like(disc)))
            eigvals.append((tr + root) / 2)
            eigvals.append((tr - root) / 2)

        else:
            raise RuntimeError(f"unable: unresolved {size}x{size} block at rows {i0}:{i1}")

    return torch.stack(eigvals), blocks

'''
The famous QR Iteration with or without 2x2 shift
Inputs: 
    A: torch.Tensor - matrix to find eigenvalues
Returns:
    eigvals: torch.Tensor - list of eigenvalues
Algorithm:
    Convert matrix to upper hessenberg:
    QR the upper hessenberg to obtain another upper hessenberg.
    Then form RQ and do the same.
'''
def eig_vals_qr_iteration(A: torch.Tensor,
                          shifted: bool = False,
                          max_iter: int = 500,
                          tol = 1e-9) -> list[torch.Tensor]:
    n = A.shape[-1]
    _, H = hessenberg(A)
    for _ in range(max_iter): 
        shift = H[..., -1, -1]
        H = H - shifted * shift * torch.eye(n, dtype = A.dtype)

        if torch.isnan(H).any().item():
            print(H)
            raise ValueError("H  has some nan value")
        Q, R = qr(H)
        H = R @ Q + shifted * shift * torch.eye(n, dtype = A.dtype)
    eigvals, blocks = schur_like_eigvals(H, tol)
    return eigvals

'''
Convert matrix to upper-hessenberg

Inputs:
    A: torch.Tensor - matrix to convert
Returns:
    tuple - (orthogonal transform, transformed matrix)
'''
def hessenberg(A: torch.Tensor) -> tuple:
    m, n = A.shape[-2:]
    batch_size = list(A.shape[:-2])
    assert m==n, "A must be square"

    H = A.clone()
    Q = torch.eye(m, dtype=A.dtype).expand(*batch_size, m, m)
    for idx in range(m-2):
        principal_subcolumn = H[..., idx+1:, idx]
        P = householder_reflection(principal_subcolumn) 
        H[..., idx+1:, idx:] = P.mT @ H[..., idx+1:, idx:]
        H[..., :, idx+1:] = H[..., :, idx+1:] @ P
        Q[..., :, idx+1:] = Q[..., :, idx+1:] @ P
    return  Q, H

'''
Non-Batched Implicit QR iteration w/ Francis step
Inputs:
    A: torch.Tensor - Matrix whose eigenvalues are to be found 
    tol: float(1e-6) - tolerance for invariant subspace 
Returns:
    torch.Tensor - set of eigenvalues
'''
def eig_vals_qr_iteration_implicit(A: torch.Tensor, tol: float = 1e-9) -> torch.Tensor:
    m, n = A.shape[-2:]


    l = 0 
    u = n 
    _, H = hessenberg(A)
    while u-l > 2:
        for idx in range(l,u-2):
            # print(f"{idx=}")
            shift = -1
            if idx == l:
                shifted_column_reduced = francis_shift(H[..., l:u, l:u])[...,:3]
            else: 
                shifted_column_reduced = H[..., idx:3+idx, idx + shift]
            Q = householder_reflection(shifted_column_reduced)
              
            H[..., idx:3+idx, :] = Q @ H[..., idx:3+idx, :]
            H[..., :, idx:3+idx] = H[..., :, idx:3+idx] @ Q.mT
        # Correction
        idx = u-2
        shift = -1
        shifted_column_reduced = H[..., idx:2+idx, idx + shift].clone()
        Q = householder_reflection(shifted_column_reduced) 
        
        H[..., idx:2+idx, :] = Q @ H[..., idx:2+idx, :]
        H[..., :, idx:2+idx] = H[..., :, idx:2+idx] @ Q.mT
        blocks = block_checking(H[..., l:u, l:u])
        tup_size = blocks[0][1] - blocks[0][0]
        l_old = l 
        if tup_size<=2:
            l = blocks[0][1]+l_old
            H[..., l:u, :l] = 0
        tup_size = blocks[-1][1] - blocks[-1][0]
        if tup_size<=2:
            u = blocks[-1][0]+l_old
            H[..., u:n, :u] = 0
    eigvals, blocks = schur_like_eigvals(H, tol)
    return eigvals 

'''
Evaluates whether blocks have seperated
Inputs:
    T: torch.Tensor - idealized upper triangular
    tol: float(1e-9) - tolerance for split
Returns:
    list[tuple] - list of combined blocks with start and end points
'''
def block_checking(T: torch.Tensor, tol: float = 1e-9) -> list[tuple]:
    n = T.shape[-1]
    blocks = []

    start = 0
    for k in range(1, n):
        split = abs(T[k, k - 1]).item() <= tol * ( # Heuristic
            abs(T[k - 1, k - 1]).item() + abs(T[k, k]).item() + 1.0
        )
        if split:
            blocks.append((start, k))
            start = k
    blocks.append((start, n))
    return blocks

'''
Given upper Hessenberg matrix as input, use the trailing 2x2 block to develop a shifted column
Input:
    H: torch.Tensor - Upper Hessenberg matrix
Returns:
    shifted_column: torch.Tensor
'''
def francis_shift(H: torch.Tensor) -> torch.Tensor:
    m, n = H.shape[-2:]
    batch_size = H.shape[:-2]
    shifted_column = torch.zeros((*batch_size, m), dtype = H.dtype)
    trailing_det = H[..., -2, -2] * H[..., -1, -1] - H[..., -2, -1] * H[..., -1, -2]
    trailing_trace = H[..., -2, -2] + H[..., -1, -1]
    shifted_column[..., 0] = (
            H[..., 0, 0] * H[..., 0, 0] + H[..., 1, 0] * H[..., 0, 1] + 
            trailing_det - trailing_trace * H[..., 0, 0]
            )
    shifted_column[..., 1] = (
            H[..., 0, 0] * H[..., 1, 0] + H[..., 1, 0] * H[..., 1, 1] -
            trailing_trace * H[..., 1, 0]
            )
    shifted_column[..., 2] = (
            H[..., 1, 0] * H[..., 2, 1]
            )

    return shifted_column 
