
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
Creates householder reflection matrix for x to e_dim
Inputs:
    x: torch.Tensor - vector to reflect
    axis: int(0) - canonical basis vector to reflect to
Returns:
    torch.Tensor - rank n-1 householder reflection matrix
'''
def householder_reflection(x: torch.Tensor, axis: int = 0) -> torch.Tensor:
    n = x.shape[-1]
    batch_size = list(x.shape[:-1])
    assert axis < n, "Please ensure x lies in the correct dimensional space"
    tail_norm = torch.norm(x[..., 1:], dim = -1)

    scale = torch.amax(torch.abs(x), dim=-1)
    safe_scale = torch.where(
            scale >0,
            scale,
            torch.ones_like(scale),
            )
    y = x / safe_scale[..., None]
    norm_y = torch.norm(y, dim=-1)
    sign = torch.where(
            y[..., 0] >= 0,
            torch.ones_like(y[..., 0]),
            -torch.ones_like(y[..., 0])
            )
    v = y.clone()
    v[..., 0] += sign * norm_y
    norm_v_squared = torch.sum(v * v, dim=-1)

    valid = (tail_norm > 0) & (norm_v_squared > 0) 

    beta = torch.where(
            valid,
            2 / torch.where(
                norm_v_squared > 0,
                norm_v_squared,
                torch.ones_like(norm_v_squared),
                ),
            torch.zeros_like(norm_v_squared),
            )
    outer = torch.einsum("...i,...j->...ij", v, v)
   
    identity = torch.eye(n, dtype=x.dtype).expand(*batch_size, n, n)
    return identity - beta[..., None, None] * outer 
'''
Computes givens rotation matrix components for given vector
Inputs:
    x: torch.Tensor - vector to be reflected
    axis_1: int - axis to be reflected into 
    axis_2: int - axis to be 0'd
Returns:
    torch.Tensor - 2x2 matrix containing components to transform 
'''
def givens_rotation(x: torch.Tensor, axis1: int, axis2: int) -> torch.Tensor:
    n = x.shape[-1]
    batch_axis = x.shape[:-1])
    assert axis1 < n and axis2 < n, "Please ensure x lies in the correct dimensional space"

    G = torch.zeros((2,2), dtype=x.dtype).expand(*batch_axis,2,2)
    max_el = torch.max(x[...,[axis1, axis2]], dim=-1).values
    r = max_el * torch.sqrt(x[..., axis1]**2 / max_el**2 + x[..., axis2] / max_el**2)
    G[..., 0, 0] = x[..., axis1] / r
    G[..., 0, 1] = x[..., axis2] / r
    G[..., 1, 0] = -G[..., 0, 1]
    G[..., 1, 1] = G[..., 0, 0]

    return G 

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
    diagonals of R have no convention here. Q is neither forced to be set to + or - 1
'''

def qr_householder(A: torch.Tensor) -> list[torch.Tensor]:

    m, n = A.shape[-2:]
    batch_size = A.shape[:-2]
    Qt = torch.eye(m, dtype=A.dtype).expand(*batch_size, m,m)
    for idx in range(m-1):
        principal_subcolumn = A[..., idx:, idx]
        cartesian_basis_vector = torch.zeros_like(principal_subcolumn)
        cartesian_basis_vector[..., 0] = 1
        hyperplane_normal_vec = (principal_subcolumn + 
                    torch.sign(principal_subcolumn[0]) * 
                    torch.norm(principal_subcolumn, dim = -1) *  
                    cartesian_basis_vector
                    )
        norm_hyperplane_normal_vec = torch.einsum("...i,...i->...",hyperplane_normal_vec, hyperplane_normal_vec)
                
        Qt[..., idx:, :] = (Qt[..., idx:, :] - 
             2 * torch.einsum("...i,...j->...ij", hyperplane_normal_vec,
                              torch.einsum("...i,...ij->...j", hyperplane_normal_vec, Qt[..., idx:, :])
                        ) / 
                norm_hyperplane_normal_vec
             )

        A[..., idx:, idx:] = (A[..., idx:, idx:] - 
             2 * torch.einsum("...i,...j->...ij", hyperplane_normal_vec,
                              torch.einsum("...i,...ij->...j", hyperplane_normal_vec, A[..., idx:, idx:])
                        ) / 
                norm_hyperplane_normal_vec
             )
    # Qt[..., -1:,:]*=torch.sign(A[-1,-1])
    # A[..., -1,-1]*=torch.sign(A[-1,-1])
 
    return [Qt.T, A]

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
    num_rows, num_cols = A.shape[-2], A.shape[-1]
    for idx in range(num_cols):
        col = A[..., :, idx]
        norm_col = torch.norm(col)
        normed_col = col/norm_col

        R[idx, idx:] = torch.einsum("...i,...ij->...j", normed_col, A[..., :, idx:])
        A[:, idx:] -= R[idx, idx:]*normed_col[..., torch.newaxis].expand(num_rows,num_cols-idx)
        A[:, idx] = normed_col
        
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
    num_rows, num_cols = A.shape[-2], A.shape[-1]

    for idx in range(num_cols):
        col = A[:, idx]
        R[..., :idx, idx] = torch.einsum("...ij,...i->...j", A[..., :, :idx], col)
        A[..., :, idx] -= torch.einsum("...ij,...j->...i", A[..., :, :idx], R[..., :idx, idx])

        R[..., idx, idx] = torch.norm(A[..., :, idx], dim=-1)
        A[..., :, idx] /= R[..., idx, idx] 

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
