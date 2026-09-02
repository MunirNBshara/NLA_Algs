
import torch

'''
Performs LU Decomposition on given input matrix A.
Inputs: 
    A: torch.Tensor - Matrix to be decomposed
    type: str("Naive") - algorithm for decomposition 
Returns: 
    [P, A, Q]: list[torch.Tensor] - Decomposed Matrix

Accepted type:
   "Naive", "Row-Pivoting", "Full-Pivoting", "Rook-Pivoting"
'''
def lu(A: torch.Tensor, 
       type: str = "Rook-Pivoting") -> list[torch.Tensor]:
    leading_axis = list(A.shape[:-2])
    P = torch.eye(A.shape[-2],dtype=A.dtype).expand(*leading_axis,-1,-1)
    Q = torch.eye(A.shape[-1],dtype=A.dtype).expand(*leading_axis,-1,-1)
    if type == "Naive":
        [A] = lu_naive(A) 
    elif type == "Row-Pivoting":
        P,A = lu_row_pivoting(A)
    elif type == "Full-Pivoting":
        P,A,Q = lu_full_pivoting(A)
    elif type == "Rook-Pivoting":
        P,A,Q = lu_rook_pivoting(A)
    else:
        raise ValueError("parameter named <type> is invalid! Check docs.")
    return [P, A, Q]

'''
Performs LU Decomposition without pivoting in anyway.
Inputs:
    A: torch.Tensor - Matrix to be decomposed
Returns:
    [A]: list[torch.Tensor] - LU inplace transformation with L being unitriangular matrix 

Algorithm:
    for idx in A:
        divide A[idx:,idx] /A[idx,idx]
        update principal submatrix by removing outer products
'''
def lu_naive(A: torch.Tensor) -> list[torch.Tensor]:

    print("LU decomposition using Naive i.e. lacking pivots")

    m, n = A.shape[-2:]

    for idx in range(n-1):
        pivot = A[..., idx, idx]
        A[..., idx+1:, idx] /= pivot 
        A[..., idx+1:, idx+1:] -= torch.einsum("...i,...j->...ij",A[..., idx+1:, idx],A[..., idx, idx+1:])
    return [A]

'''
Performs LU Decomposition with row pivoting. Column pivoting is the same just transposed.
Inputs:
    A: torch.Tensor - Matrix to be decomposed
Returns:
    [P,A]: list[torch.Tensor] - P being a permutation matrix,
        LU inplace transformation with L being unitriangular matrix 

Algorithm:
    for idx in A:
        look below of idx,idx index for max
        swap the two rows
        divide A[idx:,idx] /A[idx,idx]
        update principal submatrix by removing outer products
'''
def lu_row_pivoting(A: torch.Tensor) -> list[torch.Tensor]:

    m, n = A.shape[-2:]
    batch_size = A.shape[:-2]
    p_list = torch.arange(0, m, dtype=torch.int32).expand(*batch_size, m)

    for idx in range(m-1):
        pivot_idx = (idx + torch.argmax(torch.abs(A[..., idx:, idx]),dim=-1)).item()
        A[..., [idx, pivot_idx],:] = A[..., [pivot_idx, idx],:]
        p_list[..., [idx, pivot_idx]] = p_list[..., [pivot_idx, idx]]

        pivot = A[..., idx,idx]
        A[..., idx+1:, idx] /= pivot
        A[..., idx+1:, idx+1:] -= torch.einsum("...i,...j->...ij",A[..., idx+1:, idx],A[..., idx, idx+1:])

    P = torch.eye(m, dtype=A.dtype).expand(*batch_size,m,m)[p_list]

    return [P,A]
'''
Performs LU Decomposition with full pivoting. 
Inputs:
    A: torch.Tensor - Matrix to be decomposed
Returns:
    [P,A,Q]: list[torch.Tensor] -Q,P being permutation matrices,
        LU inplace transformation with L being unitriangular matrix 

Algorithm:
    for idx in A:
        go through principal submatrix for max value
        swap the row and the col
        divide A[idx:,idx] /A[idx,idx]
        update principal submatrix by removing outer products
'''
def lu_full_pivoting(A: torch.Tensor) -> list[torch.Tensor]:
    m, n = A.shape[-2:]
    leading_axis = A.shape[:-2]

    p_list = torch.arange(0,m,dtype=torch.int32).expand(*leading_axis, -1)
    q_list = torch.arange(0,n,dtype=torch.int32).expand(*leading_axis, -1)
    for idx in range(m-1):
        flattened_pivot_idx = torch.argmax(
                torch.flatten(
                    torch.abs(A[..., idx:, idx:])
                    , start_dim = -2, end_dim = -1
                    ), dim=-1)

        row_idx, col_idx = torch.unravel_index(flattened_pivot_idx, A[..., idx:, idx:].shape)
        row_idx = row_idx.item() 
        col_idx = col_idx.item()
        col_idx+=idx
        row_idx+=idx
        
        p_list[..., [idx,row_idx]] = p_list[..., [row_idx,idx]]
        q_list[..., [idx,col_idx]] = q_list[..., [col_idx,idx]]
        A[..., [idx,row_idx],:] = A[..., [row_idx,idx],:]
        A[..., :,[idx,col_idx]] = A[..., :,[col_idx,idx]]

        pivot = A[..., idx,idx]
        A[..., idx+1:, idx]/=pivot
        
        A[..., idx+1:, idx+1:] -= torch.einsum("...i,...j->...ij",A[..., idx+1:, idx],A[..., idx, idx+1:])

    P = torch.eye(m, dtype=A.dtype).expand(*leading_axis,m,m)[p_list]
    Q = torch.eye(n, dtype=A.dtype).expand(*leading_axis,n,n)[q_list]
    return [P,A,Q]
'''
Non-batched Performs LU Decomposition with rook pivoting. 
Inputs:
    A: torch.Tensor - Matrix to be decomposed
Returns:
    [P,A,Q]: list[torch.Tensor] -Q,P being permutation matrices,
        LU inplace transformation with L being unitriangular matrix 

Memory bound/GPU algorithm: NOT IMPLEMENTED(EASILY DONE)
    for column in A:
        repeat until reoccurence
            look through row for greatest val
            look through col for greatest val
        make necessary swaps
        update swaps
        update principal submatrix

Compute bound algorithm: IMPLEMENTED
    for column in A;
        repeat until reoccurence
            look through row for greatest val
            look through col for greatest val
            (while looking we update the rows and cols based on previous pivots)
            (these are kept in a datastructure to remember which have been updated and for how long)
        make necessary swaps
        update swaps 
'''
def lu_rook_pivoting(A: torch.Tensor) -> list[torch.Tensor]:
    m, n = A.shape[-2:]

    p_list = torch.arange(m, dtype=torch.int32)
    q_list = torch.arange(n, dtype=torch.int32)

    p_cache = torch.zeros(m, dtype=torch.int32)
    q_cache = torch.zeros(n, dtype=torch.int32)

    for idx in range(n):
        row=idx
        col=idx
        row_prev=-1
        col_prev=-1
        while row!=row_prev or col!=col_prev:
            # row search
            curr_row = A[row,idx:]
            last_row_update = p_cache[p_list[row]]
            last_col_updates = q_cache[q_list[idx:]]
            last_updates = torch.max(last_row_update,last_col_updates)

            for idx_pivot_update in range(min(last_updates),idx):
                mask = last_updates<=idx_pivot_update
                curr_row[mask] -= (A[row,idx_pivot_update] * A[idx_pivot_update,idx:])[mask]
                last_updates[mask] = last_updates[mask]+1
            A[row,idx:] = curr_row
            p_cache[p_list[row]] = idx
            col_prev = col
            col = idx+int(torch.argmax(curr_row).item())
           
            # col search
            curr_col = A[idx:,col] 
            last_row_updates = p_cache[p_list[idx:]]
            last_col_update = q_cache[q_list[col]]
            last_updates = torch.max(last_row_updates,last_col_update)

            for idx_pivot_update in range(min(last_updates),idx):
                mask = last_updates<=idx_pivot_update
                curr_col[mask] -= (A[idx_pivot_update,col] * A[idx:,idx_pivot_update])[mask]
                last_updates[mask] = last_updates[mask]+1
            A[idx:,col] = curr_col
            q_cache[q_list[col]] = idx
            row_prev = row
            row = idx+int(torch.argmax(curr_col).item())
        
        p_list[[idx,row]] = p_list[[row,idx]]
        q_list[[idx,col]] = q_list[[col,idx]]
        A[[idx,row],:] = A[[row,idx],:]
        A[:,[idx,col]] = A[:,[col,idx]]

        pivot = A[idx,idx]
        if(idx<m-1):
            A[idx+1:,idx]/=pivot

    P = torch.eye(m, dtype=A.dtype)[p_list]
    Q = torch.eye(n, dtype=A.dtype)[q_list]
    return [P,A,Q]
