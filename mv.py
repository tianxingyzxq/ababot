#SPDX-FileCopyrightText: © 2025 Paul Myles Eugenio <pamyeuge@iu.edu>
#SPDX-License-Identifier: BSD-3-Clause

# mv-class for storing & handling embeddings

import numpy as np
from typing import List, Callable

def softmax(x, T=0.001):
    """Basic softmax with temperature."""
    x = np.asarray(x)
    x = x - np.max(x)  # stability
    exps = np.exp(x / T)
    return exps / np.sum(exps)

def normalize_softmax(x, T=0.001):
    """Normalize vector then apply softmax."""
    x = np.asarray(x)
    norm = np.linalg.norm(x)
    if norm > 0:
        x = x / norm
    x = x - np.max(x)
    exps = np.exp(x / T)
    return exps / np.sum(exps)

def apply_chain(ctx: List[np.ndarray], P_chain: List[np.ndarray]) -> np.ndarray:
    """
    Applies a projector chain to a trailing context window.

    Args:
        ctx: list of token vectors (length ≥ 2)
        P_chain: list of projectors [P_{n,2}, ..., P_{n,n}]

    Returns:
        Projected compressed vector ṽ^{(n)} ∈ ℝ^{μ_n}
    """
    K = len(P_chain)
    if len(ctx) < K + 1:
        return np.zeros(P_chain[-1].shape[0])  # Not enough context → return zero

    ctx_slice = ctx[-(K+1):]  # Use last K+1 tokens

    # First contraction: P_{n,2} ⊗ v₁ ⊗ v₂
    packed = np.einsum("aij,i,j", P_chain[0], ctx_slice[0], ctx_slice[1])

    # Iteratively apply P_{n,k} for k > 2
    for k in range(1, K):
        vk = ctx_slice[k + 1]
        packed = np.einsum("a,j->aj", packed, vk)
        packed = np.einsum("Aaj,aj->A", P_chain[k], packed)

    return packed

def retokenize_left_projectors(P_chain: list, verbose: bool = False) -> list: # mv-class helper function (Note: This should generically work for any P-chain, even Gvv)
    """
    Recursively constructs left-gauge projector chain from right-gauge P_chain.

    Args:
        P_chain: list of right-gauge projectors for a given α and depth n:
                 [P_{n,2}, P_{n,3}, ..., P_{n,n}]
                 Each P has shape (μ_k, μ_{k-1}, j_k) — for increasing k.
        verbose: if True, prints the shape of each left projector as it's created

    Returns:
        List of left-gauge projectors [P_{L,2}, P_{L,3}, ..., P_{L,n}],
        where each P_{L,k} has shape (μ_k, j_1, μ_{k-1}) — new token enters on the left.
    """
    n = len(P_chain) + 1  # total number of layers
    P_left = [P_chain[0]]  # base case: P_{L,2} = P_{n,2}, shape (μ_2, j_1, j_2)

    if verbose:
        print(f"P_L[2].shape = {P_left[0].shape}")

    # Recursively build P_{L,k} for k = 3 to n
    for k in range(3, n + 1):
        P_nk = P_chain[k - 2]     # P_{n,k}, shape (μ_k, μ_{k-1}', j_k)
        P_nk_1 = P_chain[k - 3]   # P_{n,k-1}, shape (μ_{k-1}, μ_{k-2}, j_{k-1})
        P_L_km1 = P_left[-1]      # P_{L,k-1}, shape (μ_{k-1}', j_1, μ_{k-2})

        # Step 1: Combine P_{n,k} with P_{L,k-1}
        temp = np.einsum("abc,bde->acde", P_nk, P_L_km1)
        # temp shape: (μ_k, j_1, μ_{k-2}, j_k)

        # Step 2: Combine result with P_{n,k-1} to eliminate j_k
        result = np.einsum("abcd,edb->ace", temp, P_nk_1)
        # result shape: (μ_k, j_1, μ_{k-1})

        if verbose:
            print(f"P_L[{k}].shape = {result.shape}")

        P_left.append(result)
    return P_left # in left-to-right order: [P_{L,2}, ..., P_{L,n}]

class mv:
    def __init__(self, mv_formatted: List[List[List[np.ndarray]]]):
        """
        Initializes mv object from formatted memory embeddings.

        Each α is a list of depth-wise memory units:
        [
          [m1],                                # depth 1
          [P_{2,2}, m2],                       # depth 2
          [P_{3,2}, P_{3,3}, m3],              # depth 3
          ...
        ]
        """
        self._mv = mv_formatted
        self.remove_duplicates()

    def mv(self, ctx: List[np.ndarray], f: Callable = None) -> np.ndarray:
        """
        Computes embedding activation vector from a given context.

        For each α:
            a_α = ∑ₙ m^{(n)}_α ⋅ ṽ^{(n)}_ctx

        Args:
            ctx: list of token vectors
            f: optional transformation function on activations (default: normalize+softmax)

        Returns:
            np.ndarray of shape (num_embeddings,), giving key activation scores.
        """
        a_vec = []

        for alpha_layers in self._mv:
            a_total = 0.0  # Sum contributions across depths

            for layer in alpha_layers:
                if len(layer) == 1:
                    # n = 1: monogram memory (no projectors)
                    m1 = layer[0]
                    v1 = ctx[-1] if len(ctx) > 0 else np.zeros_like(m1)
                    a_total += np.dot(m1.flatten(), v1)
                else:
                    # n > 1: use projector chain
                    *P_chain, m_cap = layer
                    v_proj = apply_chain(ctx, P_chain)  # get ṽ^{(n)}
                    a_total += np.dot(m_cap.flatten(), v_proj)

            a_vec.append(a_total)

        a_vec = np.array(a_vec)

        if f is None:
            f = lambda x: softmax(x, T=0.001) #normalize_softmax(x, T=0.001)

        return f(a_vec)

    def mvx(self, ctx: List[np.ndarray]) -> np.ndarray:
        """
        Computes next-token prediction matrix for each embedding α.
    
        For each α and each depth n:
            mvx_α^{(n)}[k] = m ⋅ ṽ^{(n-1)}[μ_n, k]
    
        Args:
            ctx: list of token vectors
    
        Returns:
            mvx: np.ndarray of shape (num_embeddings, vocab_dim)
        """
        d = None  # will be inferred from first contribution
        mvx_matrix = []
    
        for alpha_layers in self._mv:
            mvx_alpha = None  # accumulator for embedding α
    
            for layer in alpha_layers:
                if len(layer) == 1:
                    # Monogram case (n = 1): return m1 directly as contribution
                    m1 = layer[0]
                    contrib = m1.flatten()  # shape: (d,)
    
                else:
                    # n ≥ 2 case
                    *P_chain, m_cap = layer
    
                    if len(P_chain) == 1:
                        # Bigram case (n = 2): P_{2,2}[μ₂, j, k], ctx = [v_j]
                        P_last = P_chain[0]
                        if len(ctx) < 1:
                            contrib = np.zeros(P_last.shape[-1])  # fallback if no context
                        else:
                            v1 = ctx[-1]  # trailing token
                            # Compute projected tensor: \tilde{v}^{(1)}_{μ₂, k} = P_{μ₂,j,k} ⋅ v_j
                            intermediate = np.einsum("aik,i->ak", P_last, v1)
                            # Combine with m^{(2)}_{α,μ₂}
                            contrib = np.einsum("a,ak->k", m_cap.flatten(), intermediate)
    
                    else:
                        # General n > 2 case
                        P_last = P_chain[-1]         # final projector P_{n,n}
                        P_prefix = P_chain[:-1]      # prefix projectors
    
                        # Compute packed smooth token ṽ^{(n-1)}
                        v_proj = apply_chain(ctx, P_prefix)
    
                        # Apply final projector: P_{n,n}[μ_n, μ_{n-1}, k] ⋅ ṽ^{(n-1)}
                        intermediate = np.einsum("ijk,j->ik", P_last, v_proj)
    
                        # Contract with m_cap to get value vector over k
                        contrib = np.einsum("i,ik->k", m_cap.flatten(), intermediate)
    
                # Accumulate over n
                if mvx_alpha is None:
                    mvx_alpha = contrib
                else:
                    mvx_alpha += contrib
    
            if d is None:
                d = mvx_alpha.shape[0]  # determine vocab size
    
            mvx_matrix.append(mvx_alpha)
    
        return np.stack(mvx_matrix)  # shape: (N_alpha, d)
    

    def beta(self, base: float = 10.0):
        """
        Rescales each m^{(n)} by base^n to bias deeper memories.
    
        Args:
            base: The exponential scaling base (default: 10)
        """
        for alpha_layers in self._mv:
            for n, layer in enumerate(alpha_layers):
                m_cap = layer[-1]
                layer[-1] = base**(n+1) * m_cap  # n+1 = depth level
    
    def unbeta(self, base: float = 10.0):
        """
        Reverses beta scaling applied to m^{(n)} tensors.
    
        Args:
            base: The exponential scaling base used in beta() (default: 10)
        """
        for alpha_layers in self._mv:
            for n, layer in enumerate(alpha_layers):
                m_cap = layer[-1]
                layer[-1] = m_cap / base**(n+1)

    def remove_duplicates(self, tol=1e-12):
        """
        Removes duplicate memory entries from self._mv.
        Two memory entries are considered duplicates if all layers match up to tolerance.
    
        Args:
            tol: tolerance for equality checks (default: 1e-12)
        """
        unique_mv = []
    
        for entry in self._mv:
            is_duplicate = False
    
            for u in unique_mv:
                if len(u) != len(entry):
                    continue
    
                layers_equal = True
                for l1, l2 in zip(entry, u):
                    if len(l1) != len(l2):
                        layers_equal = False
                        break
                    for a, b in zip(l1, l2):
                        if not np.allclose(a, b, atol=tol):
                            layers_equal = False
                            break
                    if not layers_equal:
                        break
    
                if layers_equal:
                    is_duplicate = True
                    break
    
            if not is_duplicate:
                unique_mv.append(entry)
    
        self._mv = unique_mv

