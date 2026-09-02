

import torch
from matrix_inverse import matrix_inverse

fudge_factor_default = 0.5
'''
Performs LDL Decomposition on given input matrix A.
Inputs: 
    A: torch.Tensor - Matrix to be decomposed
    type: str("SPD") - algorithm for decomposition 
Returns: 
    [P, D, Lt]: list[torch.Tensor] - Decomposed Matrix

Accepted type:
   "Pivoting"
'''
def ldl(A: torch.Tensor, 
        type: str = "Pivoting",
        fudge_factor: float = fudge_factor_default) -> list[torch.Tensor]:

    m, n = A.shape[-2:]
    batch_size = A.shape[:-2]
    P = torch.eye(A.shape[-1],dtype=A.dtype).expand(*batch_size, m, m) 
    if type == "Pivoting":
        P,D,Lt = ldl_pivoting(A, fudge_factor) 
    else:
        raise ValueError("parameter named <type> is invalid! Check docs.")
    return [P, D, Lt]


'''
Non-batched
Performs LDL Decomposition on given input matrix A
Inputs:
    A: torch.Tensor - Matrix to be decomposed
    fudge_factor: float - tolerance for when 2x2 pivot is necessary
Returns:
    [P,D,A]: list[torch.Tensor] - Block diagonal pivots in D 

Algorithm:
    for col in A:
        check ratio of diag/max in row
        if less then look at new diag and find max in that row

        repeat until either as satisfied or we get a cycle

        if we get a cycle then do regular pivot update
        otherwise do a 2x2 pivot update

'''
def ldl_pivoting(A: torch.Tensor,
                 fudge_factor: float = fudge_factor_default) -> list[torch.Tensor]:
    
    m, n = A.shape[-2:]
    batch_size = A.shape[:-2]
    p = torch.arange(0,n,dtype=torch.int32)
    D = torch.eye(n, dtype=torch.float64)

    idx = 0
    while idx < n:
        past_pivot_idx = -1
        curr_pivot_idx = idx
        curr_pivot_val = A[curr_pivot_idx,curr_pivot_idx]
        curr_contender_idx = idx + int(torch.argmax(torch.abs(A[curr_pivot_idx,idx:])).item())
        curr_contender_val = A[curr_pivot_idx,curr_contender_idx]

        while abs(curr_pivot_val) / (abs(curr_contender_val) + 1e-8) < fudge_factor and past_pivot_idx != curr_contender_idx: 
            past_pivot_idx = curr_pivot_idx
            curr_pivot_idx = curr_contender_idx
            curr_pivot_val = A[curr_pivot_idx,curr_pivot_idx]
            curr_contender_idx = idx + int(torch.argmax(torch.abs(A[curr_pivot_idx,idx:])).item())
            curr_contender_val = A[curr_pivot_idx,curr_contender_idx]
        if (abs(curr_pivot_val) / (abs(curr_contender_val) + 1e-8) < fudge_factor):
            # 2x2 zone
            # permute past_pivot to idx
            # permute curr_pivot to idx +1
            # set D subblock
            # compute 2x2 matrix inverse
            # apply to 2xn and compute outer product

            A[[idx,past_pivot_idx],:] = A[[past_pivot_idx,idx],:]
            A[:,[idx,past_pivot_idx]] = A[:,[past_pivot_idx,idx]]
            A[[idx+1,curr_pivot_idx],:] = A[[curr_pivot_idx,idx+1],:]
            A[:,[idx+1,curr_pivot_idx]] = A[:,[curr_pivot_idx,idx+1]] 
            p[[idx,past_pivot_idx]] = p[[past_pivot_idx,idx]]
            p[[idx+1,curr_pivot_idx]] = p[[curr_pivot_idx,idx+1]]

            D[idx:idx+2,idx:idx+2] = A[idx:idx+2,idx:idx+2]

            Dinv = matrix_inverse(D[idx:idx+2,idx:idx+2])

            old = A[idx:idx+2,idx+2:].clone()
            A[idx:idx+2,idx:] = Dinv @ old
            A[idx+2:,idx+2:] -= old.T@A[idx:idx+2,idx+2:]

            idx+=2
        else:
            A[[idx,curr_pivot_idx],:] = A[[curr_pivot_idx,idx],:]
            A[:,[idx,curr_pivot_idx]] = A[:,[curr_pivot_idx,idx]] 
            p[[idx,curr_pivot_idx]] = p[[curr_pivot_idx,idx]]

            D[idx,idx] = A[idx,idx].clone()
            old = A[idx,idx+1:].clone()
            A[idx,idx:] /= D[idx,idx]
            if(idx<n-1):
                A[idx+1:,idx+1:] -= torch.einsum("i,j->ij", old, A[idx,idx+1:])
            idx+=1

    P = torch.eye(n, dtype=torch.float64)[p]
    return [P,D,A]
