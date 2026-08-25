
import torch

'''
Performs QR Decomposition on given input matrix A.
Inputs: 
    A: torch.Tensor - Matrix to be decomposed
    type: str("Householder") - algorithm for decomposition 
Returns: 
    [Q, R]: list[torch.Tensor] - Decomposed Matrix

Accepted type:
   "Householder", "Modified-Gram-Schmidt", "Classical-Gram-Schmidt", 
   "Givens" -- NOT IMPLEMENTED
'''
def qr(A: torch.Tensor, 
       type: str = "Householder") -> list[torch.Tensor]:
    Q, R = torch.zeros_like(A), torch.zeros_like(A)    
    if type == "Householder":
        Q, R = qr_householder(A)
    elif type == "Modified-Gram-Schmidt":
        Q, R = qr_mgs(A)
    elif type == "Classical-Gram-Schmidt":
        Q, R = qr_cgs(A)
    elif type == "Givens":
        Q, R = qr_givens(A)
    else:
        raise ValueError("parameter named <type> is invalid! Check docs.")
    return [Q, R]

'''
Performs QR using Householder Reflections
Inputs: 
    A: torch.Tensor - Matrix to be decomposed
Returns: 
    [Q, R]: list[torch.Tensor] - Decomposed Matrix

Algorithm:
    for idx,col in A
       v = col[idx:] + sign(col[idx]) norm(col[idx:]) e_idx
       Q.T[idx:, idx:] = (I - 2 vv^T / (v^T v)) @ Q.T[idx:, idx:]
       A[idx:, idx:] = (I - 2 vv^T / (v^T v)) @ A[idx:, idx:]
    R = A
'''
def qr_householder(A: torch.Tensor) -> list[torch.Tensor]:

    num_rows, num_cols = A.shape
    Qt = torch.eye(num_rows, dtype=A.dtype)
    for idx in range(num_cols):
        principal_subcolumn = A[idx:,idx]
        cartesian_basis_vector = torch.zeros_like(principal_subcolumn)
        cartesian_basis_vector[0] = 1
        hyperplane_normal_vec = (principal_subcolumn + 
                    torch.sign(principal_subcolumn[0]) * 
                    torch.norm(principal_subcolumn) *  
                    cartesian_basis_vector
                    )
        norm_hyperplane_normal_vec = torch.einsum("i,i->",hyperplane_normal_vec, hyperplane_normal_vec)
                
        Qt[idx:,:] = (Qt[idx:,:] - 
             2 * torch.einsum("i,j->ij", hyperplane_normal_vec,
                              torch.einsum("i,ij->j", hyperplane_normal_vec, Qt[idx:,:])
                        ) / 
                norm_hyperplane_normal_vec
             )

        A[idx:,idx:] = (A[idx:,idx:] - 
             2 * torch.einsum("i,j->ij", hyperplane_normal_vec,
                              torch.einsum("i,ij->j", hyperplane_normal_vec, A[idx:,idx:])
                        ) / 
                norm_hyperplane_normal_vec
             )
 
    return [Qt.T,A]

'''
Performs QR using Modified Gram Schmidt
Inputs: 
    A: torch.Tensor - Matrix to be decomposed
Returns: 
    [Q, R]: list[torch.Tensor] - Decomposed Matrix

Algorithm:
    for col in A
        normalize it.
        similarity onto every column after it(this is the row of R)
        subtract that projection from every column.
'''
def qr_mgs(A: torch.Tensor) -> list[torch.Tensor]:

    R = torch.zeros_like(A)
    num_rows, num_cols = A.shape
    for idx in range(num_cols):
        col = A[:,idx]
        norm_col = torch.norm(col)
        normed_col = col/norm_col

        R[idx,idx:] = torch.einsum("i,ij->j", normed_col,A[:,idx:])
        A[:,idx:] -= R[idx,idx:]*normed_col[...,torch.newaxis].expand(num_rows,num_cols-idx)
        A[:,idx] = normed_col
        
    return [A, R]




'''
Performs QR using Classical Gram Schmidt
Inputs: 
    A: torch.Tensor - Matrix to be decomposed
Returns: 
    [Q, R]: list[torch.Tensor] - Decomposed Matrix

Algorithm: 
    for col in A
        find similarity with all previous vectors (column of R)
        subtract projections
        normalize new projected vector
'''
def qr_cgs(A: torch.Tensor) -> list[torch.Tensor]:
    
    R = torch.zeros_like(A)
    num_rows, num_cols = A.shape

    for idx in range(num_cols):
        col = A[:,idx]
        R[:idx,idx] = torch.einsum("ij,i->j", A[:,:idx], col)
        A[:,idx] -= torch.einsum("ij,j->i", A[:,:idx], R[:idx,idx])

        R[idx,idx] = torch.norm(A[:,idx])
        A[:,idx] /= R[idx,idx] 

    return [A,R]

'''
Performs QR using Givens
Inputs: 
    A: torch.Tensor - Matrix to be decomposed
Returns: 
    [Q, R]: list[torch.Tensor] - Decomposed Matrix

Algorithm:
    TODO: No efficient implementation can exist without sparse data structure.
    Dense givens:

'''
def qr_givens(A: torch.Tensor) -> list[torch.Tensor]:
 
    num_rows, num_cols = A.shape

    for col in range(num_cols):
        for row in range(col+1, num_cols):
            max_entry = max(A[col,col],A[row,col])
            r = max_entry * torch.sqrt((A[col,col]/max_entry)**2 + (A[row,col]/max_entry)**2)

            a = A[col,col] / r
            b = A[row,col] / r
            c = -b
            d = a




    return [torch.zeros(1),torch.zeros(2)]
