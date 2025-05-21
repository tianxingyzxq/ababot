# SVD-based compression (completes the disentanglement of the featuremaps --> produces embedding-specific projector maps)
#SPDX-FileCopyrightText: © 2025 Paul Myles Eugenio <pamyeuge@iu.edu>
#SPDX-License-Identifier: BSD-3-Clause

import numpy as np

def compress_mP(M, P, tol=1e-12):
    """
    Compresses the pair of tensors M and P.

    Parameters:
      M : ndarray
          A 2-index tensor with indices (xi, mu1) of shape (xi, mu1).
      P : ndarray
          A 3-index tensor with indices (mu1, mu2, k) of shape (mu1, mu2, k).
      tol : float
          Tolerance for truncating near-zero singular values.

    Returns:
      m : ndarray
          A compressed tensor with indices (xi, beta) where beta corresponds to
          the retained singular values (with singular values absorbed).
      P_prime : ndarray
          The compressed tensor with indices (beta, mu2, k), obtained by contracting
          V (from the SVD of M) with P.
    """
    # Check the consistency of dimensions.
    xi, mu1 = M.shape
    mu1_p, mu2, k = P.shape
    if mu1 != mu1_p:
        raise ValueError("Dimension mismatch: M has second dimension %d but P has first dimension %d" % (mu1, mu1_p))

    # -------------------------------
    # Step 1: SVD on M.
    # We compute the SVD: M = U * diag(s) * Vh, with M_{xi, mu1} = m_{xi, beta} V_{beta, mu1},
    # where we absorb the singular values into m.
    U, s, Vh = np.linalg.svd(M, full_matrices=False)
    
    # Retain only singular values above the tolerance.
    r = np.sum(s > tol)
    U = U[:, :r]     # Shape: (xi, r)
    s = s[:r]        # Shape: (r,)
    V = Vh[:r, :]    # Shape: (r, mu1)
    
    # Absorb the singular values into U to form m.
    # That is, m_{xi, beta} = U_{xi, beta} * s_beta.
    m = U * s[None, :]  # Broadcasting multiplies each column of U by the corresponding s
    
    # -------------------------------
    # Step 2: Contract V with P.
    # Compute P'_{beta, mu2, k} = sum_{mu1} V_{beta, mu1} * P_{mu1, mu2, k}.
    P_prime = np.einsum('bm,mtk->btk', V, P)
    
    # -------------------------------
    # Return the resulting tensors.
    return m, P_prime

def compress_PP(P1, P2, tol=1e-12):
    """
    Given two tensors:
      - P1 with indices (beta1, mu2, k) of shape (D1, D2, d)
      - P2 with indices (mu2, mu3, j) of shape (D2, D3, d)
      
    This function performs:
      1. Merge indices (mu2, k) of P1 via an explicit merge matrix.
      2. SVD on the merged P1 (with singular values absorbed into U).
      3. Unmerge the second factor V to recover indices (mu2, k).
      4. Contract the unmerged V with P2 over mu2 to form T (with indices (omega, k, mu3, j)).
      5. Merge (omega, k) into a single index and (mu3, j) into a single index using explicit merge matrices.
      6. SVD on the merged T (again absorbing singular values into U').
      7. Unmerge the SVD factors: U' (back to indices (omega, k)) and V' (back to indices (mu3, j)).
      8. Contract U (from the first SVD) with the unmerged U' (from the second SVD) over omega to obtain P'
         with indices (beta1, beta2, k).
         
    The function returns the two 3-index tensors:
         P_prime with indices (beta1, beta2, k)
         V_prime with indices (beta2, mu3, j)
    """
    # Check dimensions
    D1, D2, d = P1.shape
    D2_p, D3, d2 = P2.shape
    assert D2 == D2_p and d == d2, "Dimensions of P1 and P2 do not match."

    # -------------------------------
    # Step 1: Merge indices (mu2, k) in P1.
    # Create merge matrix M of shape (D2*d, D2, d):
    # M[beta, mu2, k] = 1 if beta == mu2*d + k, else 0.
    M = np.zeros((D2 * d, D2, d))
    for mu in range(D2):
        for k in range(d):
            beta = mu * d + k
            M[beta, mu, k] = 1.0

    # Merge P1: P1_merged[beta1, beta] = sum_{mu2,k} P1[beta1, mu2, k] * M[beta, mu2, k]
    P1_merged = np.einsum('pmk,bmk->pb', P1, M,optimize=True)  # shape: (D1, D2*d)

    # -------------------------------
    # Step 2: SVD on P1_merged.
    U, s, Vh = np.linalg.svd(P1_merged, full_matrices=False)
    # Truncate near-zero singular values:
    r = np.sum(s > tol)
    U = U[:, :r]         # shape: (D1, r)
    s = s[:r]
    V = Vh[:r, :]        # shape: (r, D2*d)
    # Absorb singular values into U:
    U = U * s            # scale each column of U by the corresponding singular value

    # -------------------------------
    # Step 3: Unmerge V.
    # We want to recover V_unmerged[omega, mu2, k] from V[omega, beta] using the transpose of M.
    V_unmerged = np.einsum('rb,bmk->rmk', V, M,optimize=True)  # shape: (r, D2, d)

    # -------------------------------
    # Step 4: Contract V_unmerged with P2 over index mu2.
    # T[omega,k,mu3,j] = sum_{mu2} V_unmerged[omega, mu2, k] * P2[mu2, mu3, j]
    T = np.einsum('rmk,mnj->rknj', V_unmerged, P2,optimize=True)  # shape: (r, d, D3, d)

    # -------------------------------
    # Step 5: Merge indices for T.
    # Merge (omega, k) into one index 'a' (dimension r*d).
    N = np.zeros((r * d, r, d))
    for o in range(r):
        for k in range(d):
            a = o * d + k
            N[a, o, k] = 1.0

    # Merge (mu3, j) into one index 'gamma' (dimension D3*d).
    R_mat = np.zeros((D3 * d, D3, d))
    for n in range(D3):
        for j in range(d):
            gamma = n * d + j
            R_mat[gamma, n, j] = 1.0

    # IMPORTANT: To use R_mat in the contraction, we need to work with its transpose.
    # Define R_T with shape (D3, d, D3*d) so that:
    # R_T[mu3, j, gamma] = R_mat[gamma, mu3, j].
    R_T = np.transpose(R_mat, (1, 2, 0))  # shape: (D3, d, D3*d)

    # Now merge T:
    # T_merged[a, gamma] = sum_{omega,k,mu3,j} N[a, omega, k] * T[omega, k, mu3, j] * R_T[mu3, j, gamma]
    T_merged = np.einsum('rknj,ark,njg->ag', T, N, R_T,optimize=True)  # shape: (r*d, D3*d)

    # -------------------------------
    # Step 6: SVD on T_merged.
    U2, s2, Vh2 = np.linalg.svd(T_merged, full_matrices=False)
    r2 = np.sum(s2 > tol)
    U2 = U2[:, :r2]     # shape: (r*d, r2)
    s2 = s2[:r2]
    V2 = Vh2[:r2, :]    # shape: (r2, D3*d)
    # Absorb singular values into U2:
    U2 = U2 * s2

    # -------------------------------
    # Step 7: Unmerge U2 to recover indices (omega, k).
    # U2 has shape (r*d, r2). We want U2_unmerged[omega, k, beta2] with shape (r, d, r2).
    N_T = np.transpose(N, (1, 2, 0))  # shape: (r, d, r*d)
    U2_unmerged = np.einsum('ab,rka->rkb', U2, N_T,optimize=True)  # shape: (r, d, r2)

    # -------------------------------
    # Step 8: Unmerge V2 to recover indices (mu3, j).
    # V2 has shape (r2, D3*d). We want V2_unmerged[beta2, mu3, j] with shape (r2, D3, d).
    # Here we can use R_T since it already has shape (D3, d, D3*d).
    V2_unmerged = np.einsum('bg,njg->bnj', V2, R_T,optimize=True)  # shape: (r2, D3, d)

    # -------------------------------
    # Step 9: Form the final tensor P_prime.
    # Contract U (from the first SVD) and U2_unmerged (from the second SVD) over index omega.
    # P_prime[beta1, beta2, k] = sum_{omega} U[beta1, omega] * U2_unmerged[omega, k, beta2]
    temp = np.einsum('pr,rkb->pkb', U, U2_unmerged,optimize=True)  # shape: (D1, d, r2)
    # Rearrange axes to get (beta1, beta2, k)
    P_prime = np.transpose(temp, (0, 2, 1))  # shape: (D1, r2, d)

    # -------------------------------
    # Return the two 3-index tensors:
    #   P_prime with indices (beta1, beta2, k)
    #   V2_unmerged (which we call V_prime) with indices (beta2, mu3, j)
    return P_prime, V2_unmerged

import copy
def compress_mPPP_z(M,P,z):
    mP_z = (copy.deepcopy(P))[:z+1]
    mP_z += [M[z]]
    mP_z.reverse()
    #mP_z[0],mP_z[1] = compress_mP(mP_z[0],mP_z[1])
    mz,Pz = compress_mP(mP_z[0],mP_z[1])
    mP_z[0] = mz; mP_z[1] = Pz
    for x in range(1,z+1): #!!! => Changing (z+1)->(z+0) skips compression of P[0]. Note, it may be faster to skip this step? And share P[0] across multiple embeddings? Idk... Maybe code needs optimizing here.
        Pl = mP_z[x]
        Pr = mP_z[x+1]
        Pl,Pr = compress_PP(Pl,Pr)
        mP_z[x] = Pl
        mP_z[x+1] = Pr
    mP_z.reverse()
    return mP_z