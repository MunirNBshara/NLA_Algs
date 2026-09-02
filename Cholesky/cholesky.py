

import torch


'''
Performs Cholesky Decomposition on given input matrix A.
Inputs: 
    A: torch.Tensor - Matrix to be decomposed
    type: str("SPD") - algorithm for decomposition 
Returns: 
    [P, L]: list[torch.Tensor] - Decomposed Matrix

Accepted type:
   "SPD", "PSD-No-Pivoting", "PSD-Pivoting"
   "LDL" is implemented on its own.
'''
def cholesky(A: torch.Tensor, 
       type: str = "SPD") -> list[torch.Tensor]:
    batch_size = A.shape[:-2] 
    m, n = A.shape[-2:] 
    P = torch.eye(m,dtype=A.dtype).expand(*batch_size,m,m)
    if type == "SPD":
        [L] = cholesky_SPD(A) 
    elif type == "PSD-No-Pivoting":
        [L] = cholesky_PSD_no_pivoting(A)
    elif type == "PSD-Pivoting":
        P,L = cholesky_PSD_pivoting(A)
    else:
        raise ValueError("parameter named <type> is invalid! Check docs.")
    return [P, L]


'''
Performs Cholesky Decomposition on givn SPD input matrix A
Inputs:
    A: torch.Tensor - Matrix to be decomposed
Returns:
    [A]: list[torch.Tensor] - Cholesky inplace transformation on upper-triangular 

Algorithm:
    for idx in A:
        divide A[idx,idx:] by sqrt(A[idx,idx])
        remove A[idx,idx:] @ A[idx,idx:].T from A[idx+1:,idx+1:]
'''
def cholesky_SPD(A: torch.Tensor) -> list[torch.Tensor]:
    print("Cholesky decomposition on SPD matrix")

    m, n = A.shape

    for idx in range(m):
        A[..., idx,idx:] = A[..., idx,idx:] / torch.sqrt(A[..., idx,idx])
        if idx<(m-1):
            A[..., idx+1:, idx+1:] -= torch.einsum("...i,...j->...ij",A[..., idx,idx+1:], A[..., idx,idx+1:])

    return [A]

'''
Performs Cholesky Decomposition on givn Symmetric PSD input matrix A without pivot
Inputs:
    A: torch.Tensor - Matrix to be decomposed
    atol: torch.Tensor - Threshold for numeric 0.0
Returns:
    [A]: list[torch.Tensor] - Cholesky inplace transformation on upper-triangular 

Algorithm:
    for idx in A: (exit condition either full matrix covered or A[idx,idx]=0)
        divide A[idx,idx:] by sqrt(A[idx,idx])
        remove A[idx,idx:] @ A[idx,idx:].T from A[idx+1:,idx+1:]
'''
def cholesky_PSD_no_pivoting(A: torch.Tensor,
                             atol: torch.Tensor = torch.tensor(1e-9,dtype=torch.float64)) -> list[torch.Tensor]:
                          
    print("Cholesky decomposition on Symmetric PSD matrix without pivoting")

    m, n = A.shape
    
    idx = 0
    atol_float = atol.item()
    while idx<m and abs(A[idx,idx])>atol_float:
        A[..., idx,idx:] = A[...,idx,idx:] / torch.sqrt(A[..., idx,idx])
        if idx<(m-1):
            A[..., idx+1:,idx+1:] -= torch.einsum("...i,...j->...ij",A[...,idx,idx+1:], A[..., idx,idx+1:])
        idx+=1
        
    return [A]

'''
Non-batched
Performs Cholesky Decomposition on givn Symmetric PSD input matrix A with symmetric pivot
Inputs:
    A: torch.Tensor - Matrix to be decomposed
    atol: torch.Tensor - Threshold for numeric 0.0
Returns:
    [P, A]: list[torch.Tensor] - P is permutation, Cholesky inplace transformation on upper-triangular

Algorithm:
    for idx in A: (exit condition either full matrix covered or A[idx,idx]=0)
        divide A[idx,idx:] by sqrt(A[idx,idx])
        remove A[idx,idx:] @ A[idx,idx:].T from A[idx+1:,idx+1:]
'''
def cholesky_PSD_pivoting(A: torch.Tensor, 
                          atol: torch.Tensor = torch.tensor(1e-9,dtype=torch.float64)) -> list[torch.Tensor]:
    print("Cholesky decomposition on Symmetric PSD matrix with diagonal pivoting")

    m, n = A.shape[:-2]
    atol_float = atol.item()
    p = torch.arange(0, m, dtype=torch.int32) 
    diags = torch.diagonal(A).clone()
    for idx in range(m):
        swap_idx = idx + torch.argmax(abs(diags[idx:])).item()
        A[[idx,swap_idx],:] = A[[swap_idx,idx],:]
        A[:,[idx,swap_idx]] = A[:,[swap_idx,idx]]
        diags[[idx,swap_idx]] = diags[[swap_idx,idx]]
        p[[idx,swap_idx]] = p[[swap_idx,idx]]
        if abs(A[idx,idx]) < atol_float:
            break
        A[idx,idx:] = A[idx,idx:].clone() / torch.sqrt(diags[idx])
        if idx<(m-1):
            A[idx+1:,idx+1:] -= torch.einsum("i,j->ij",A[idx,idx+1:], A[idx,idx+1:])
            diags[idx+1:] -= torch.einsum("i,i->i", A[idx,idx+1:], A[idx,idx+1:])
    
    P = torch.eye(m, dtype=torch.float64)[p]
    return [P, A]
