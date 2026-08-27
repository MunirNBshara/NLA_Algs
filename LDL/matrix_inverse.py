
import torch

def matrix_inverse(A: torch.Tensor) -> torch.Tensor:

    num_rows, num_cols = A.shape
    assert num_rows==num_cols, "This function is for square matrices, try left/right inverse functions(NOT IMPLEMENTED YET)"

    Ainv = torch.zeros_like(A)
    if num_rows==2: # [[a,b],[c,d]] -> [[d,-b],[-c,a]] / det(A)
       a,b,c,d = A[0,0],A[0,1],A[1,0],A[1,1]

       det = a*d - b*c

       Ainv[0,0] = d / det
       Ainv[0,1] = -b / det 
       Ainv[1,0] = -c / det 
       Ainv[1,1] = a / det 

    return Ainv



