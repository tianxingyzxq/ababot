import numpy as np
from typing import List, Union
from multiprocessing import Pool, cpu_count
from copy import deepcopy

class mPPP:
    def __init__(self, mP: List[Union[np.ndarray, List[np.ndarray]]]):
        """
        Initialize with a list of mP entries.
        Each entry is either:
        - a single vector (for m1), or
        - a list: [P{n,2}, P{n,3}, ..., P{n,n}, m_n]
        Assumes m_n have shape (1, d).
        """
        self.mP = deepcopy(mP)  # Stored directly

    def P(self, n: int, n_prime: int) -> np.ndarray:
        if n < 2 or n_prime < 2 or n_prime > n:
            raise ValueError("Invalid indices for P{n,n'}")
        return self.mP[n-1][n_prime - 2]

    def m(self, n: int) -> np.ndarray:
        if n == 1:
            return self.mP[0]
        return self.mP[n-1][-1]

    def mPv_(self, *vectors: np.ndarray) -> List[float]:
        """
        Compute scalar overlaps for each m_n with the corresponding P-chain acting on trailing vectors.
        Returns a list of scalars.
        """
        results = []
        num_vectors = len(vectors)
        num_levels = len(self.mP)
        max_n = min(num_vectors, num_levels)
        
        for n in range(1, max_n + 1):
            trailing_vs = vectors[-n:]

            if n == 1:
                scalar = np.einsum('ij,j->', self.m(1), trailing_vs[0])
            else:
                chain = self.mP[n-1]
                intermediate = trailing_vs[0]
                for i in range(n - 1):
                    P = chain[i]
                    next_vector = trailing_vs[i + 1]
                    intermediate = np.einsum('aij,i,j->a', P, intermediate, next_vector)
                # m_n has shape (1, d), intermediate has shape (d,)
                scalar = np.einsum('ij,j->', chain[-1], intermediate) # 'ij,j->' effectively unnests the (1,1) result to a scalar

            results.append(scalar)

        return results

    def mPv(self, *vectors: np.ndarray) -> float:
        """
        Returns the sum of all scalar overlaps computed by mPv_.
        """
        return sum(self.mPv_(*vectors))
    
    def mPvx(self, *vectors: np.ndarray) -> np.ndarray:
        """
        Compute the next vector prediction by summing over contributions
        from all available m_n chains that can act on trailing subsequences.
        Each contribution is a vector with a free index jx.
        """
        N = len(vectors)
        L = len(self.mP)
        if N == 0:
            return np.zeros_like(self.m(1)[0])  # m1 already has shape (1, d)

        total = None
        for n in range(1, min(N + 1, L) + 1):
            chain = self.mP[n - 1]

            if n == 1:
                contrib = chain[0]  # m1 is shape (1, d) → extract (d,)
            else:
                selected_vectors = vectors[-(n - 1):]
                if len(selected_vectors) < 2:
                    continue  # skip if not enough vectors for P{n,2}

                # Step 1: Initial projection
                intermediate = np.einsum('aij,i,j->a', chain[0], selected_vectors[0], selected_vectors[1])

                # Step 2: Inner chain contractions
                for i in range(1, n - 2):
                    P = chain[i]
                    next_vector = selected_vectors[i + 1]
                    intermediate = np.einsum('aij,i,j->a', P, intermediate, next_vector)

                # Step 3: Final projection with free index jx
                P_final = chain[-2]
                m_n = chain[-1][0]
                contrib = np.einsum('i,ijk,j->k', m_n, P_final, intermediate)

            total = contrib if total is None else total + contrib

        if total is None:
            return np.zeros_like(self.m(1)[0])  # fallback zero vector

        return total


def _mPPP_eval_mPv(args): # See mPPPa
    """Helper function for multiprocessing."""
    mppp, vectors = args
    return mppp.mPv(*vectors)

class mPPPa:
    def __init__(self, list_of_mP: List[List[Union[np.ndarray, List[np.ndarray]]]] = None, deduplicate=True):
        self.mPPPs = []
        if list_of_mP is not None:
            if deduplicate:
                list_of_mP = self._deduplicate_mP_list(list_of_mP)
            for mP in list_of_mP:
                self.add(mP)
        self.beta(); self.beta() # Bias the longer correlations
        
    @staticmethod
    def _mP_equal(mP1, mP2):
        if len(mP1) != len(mP2):
            return False
        for t1, t2 in zip(mP1, mP2):
            if isinstance(t1, list) and isinstance(t2, list):
                if not mPPPa._mP_equal(t1, t2):
                    return False
            elif not np.array_equal(t1, t2):
                return False
        return True
    
    @classmethod
    def _deduplicate_mP_list(cls, mP_list):
        unique = []
        for mP in mP_list:
            if not any(cls._mP_equal(mP, seen) for seen in unique):
                unique.append(mP)
        return unique

    def add(self, mP: List[Union[np.ndarray, List[np.ndarray]]]):
        self.mPPPs.append(mPPP(mP))

    def __getitem__(self, a: int) -> mPPP:
        return self.mPPPs[a]

    def m(self, a: int, n: int) -> np.ndarray:
        return self[a].m(n)

    def P(self, a: int, n: int, n_prime: int) -> np.ndarray:
        return self[a].P(n, n_prime)

    def mPv_a_(self, a: int, *vectors: np.ndarray) -> List[float]:
        return self[a].mPv_(*vectors)

    def mPv_a(self, a: int, *vectors: np.ndarray) -> float:
        return self[a].mPv(*vectors)
    
    def MPv(self, *vectors: np.ndarray, normalize: bool = False) -> np.ndarray:
        """
        Forms a normalized vector of mPv_a contributions across all a.
        Output is a unit vector in R^A where A = number of mPPP objects.
        Each component is proportional to mPv_a(a, *vectors), then normalized.
        """
        num_a = len(self.mPPPs)
        contribs = np.array([self.mPv_a(a, *vectors) for a in range(num_a)])
        if normalize==True:
            norm = np.linalg.norm(contribs)
            contribs = (contribs/norm if norm>0 else contribs)
        return contribs

    # Note: mPv is the sum over alpha's, giving a scalar ``entropy" which (is suppose to) measures how many alpha's contribute. (See MPv for dim(alpha) vector!)
    def mPv(self, *vectors: np.ndarray, parallel: bool = False) -> float:
        if not parallel:
            return sum(mPPP.mPv(*vectors) for mPPP in self.mPPPs)

        with Pool(min(len(self.mPPPs), cpu_count())) as pool:
            results = pool.map(
                _mPPP_eval_mPv,
                [(mppp, vectors) for mppp in self.mPPPs]
            )
        return sum(results)
    
    def mPvx_a(self, a: int, *vectors: np.ndarray) -> np.ndarray:
        return self[a].mPvx(*vectors)
    
    def MPvx(self, *vectors: np.ndarray, parallel: bool = False) -> np.ndarray:
        """
        Forms a stack of mPvx_a vectors across all a.
        Output is an array of shape (num_a, d), where each row is mPvx_a(a, *vectors).
        """
        if not self.mPPPs:
            raise ValueError("No mPPP objects to evaluate.")

        if not parallel:
            results = [self.mPvx_a(a, *vectors) for a in range(len(self.mPPPs))]
        else:
            def _mPPP_eval_mPvx(args):
                mppp, vecs = args
                return mppp.mPvx(*vecs)

            with Pool(min(len(self.mPPPs), cpu_count())) as pool:
                results = pool.map(
                    _mPPP_eval_mPvx,
                    [(mppp, vectors) for mppp in self.mPPPs]
                )

        return np.stack(results)

    # Sum over all alpha's. (You're probably looking for MPvx which is alpha-vector of v-vectors.)
    def mPvx(self, *vectors: np.ndarray, parallel: bool = False) -> np.ndarray:
        if not self.mPPPs:
            raise ValueError("No mPPP objects to evaluate.")

        if not parallel:
            return sum(mPPP.mPvx(*vectors) for mPPP in self.mPPPs)

        with Pool(min(len(self.mPPPs), cpu_count())) as pool:
            results = pool.map(
                lambda args: args[0].mPvx(*args[1]),
                [(mppp, vectors) for mppp in self.mPPPs]
            )
        return sum(results)
    
    def beta(self):
        """
        Multiply each m_n by 10**(n-1) across all mPPP objects.
        """
        for mppp in self.mPPPs:
            for n in range(1, len(mppp.mP) + 1):
                if n == 1:
                    mppp.mP[0] *= 1  # m1 stays the same
                else:
                    mppp.mP[n - 1][-1] *= 10 ** (n - 1)

    def unbeta(self):
        """
        Undo the beta scaling: multiply each m_n by 10**(1-n).
        """
        for mppp in self.mPPPs:
            for n in range(1, len(mppp.mP) + 1):
                if n == 1:
                    mppp.mP[0] *= 1  # m1 stays the same
                else:
                    mppp.mP[n - 1][-1] *= 10 ** (1 - n)

    def vPMMPvx(self, *vectors: np.ndarray, f=lambda x: x, parallel: bool = False) -> np.ndarray:
        """
        Computes a weighted sum over MPvx, using f(MPv) as weights.
        Returns a single vector over jx: sum_a f(mPv_a) * mPvx_a
        """
        weights = self.MPv(*vectors)  # shape: (a,)
        weights = f(weights)          # apply transformation
        vectors_matrix = self.MPvx(*vectors, parallel=parallel)  # shape: (a, jx)
        return np.einsum('a,aj->j', weights, vectors_matrix)

    def vPmmPvx_a(self, a: int, *vectors: np.ndarray, f=lambda x: x) -> np.ndarray:
        """
        Computes the product of f(mPv_a) and mPvx_a for a specific 'a'.
        Returns a vector over jx: f(mPv_a(a, ...)) * mPvx_a(a, ...)
        """
        weight = f(self.mPv_a(a, *vectors))
        return weight * self.mPvx_a(a, *vectors)
        
    def measure(self, vec: np.ndarray, prob_func=lambda v: v / np.sum(v)) -> int:
        vec = np.clip(vec, a_min=0, a_max=None)  # ensure non-negative

        if not np.any(vec) or np.sum(vec) == 0:
            # fallback: uniform distribution
            return np.random.choice(len(vec))

        prob = prob_func(vec)
        prob /= np.sum(prob)  # guaranteed safe now
        return np.random.choice(len(prob), p=prob)
    
    def cheap_replay_a(self, a: int) -> List[np.ndarray]:
        """
        Autoregressively generate a sequence of one-hot vectors for a given 'a',
        growing only when entropy (mPv_a) strictly increases.
        Returns the longest sequence across all one-hot seeds.
        """
        d = self[a].mP[0].shape[1]  # dimension of m1 (shape is (1, d))
        longest_sequence = []
        max_length = 0

        for i in range(d):
            seed = np.zeros(d)
            seed[i] = 1.0
            sequence = [seed]
            prev_entropy = self.mPv_a(a, seed)

            while True:
                next_vec = self.vPmmPvx_a(a, *sequence)
                next_index = self.measure(next_vec)
                next_one_hot = np.zeros(d)
                next_one_hot[next_index] = 1.0
                new_sequence = sequence + [next_one_hot]

                new_entropy = self.mPv_a(a, *new_sequence)

                if new_entropy <= prev_entropy:
                    break  # stop if entropy doesn't increase
                else:
                    sequence = new_sequence
                    prev_entropy = new_entropy

            if len(sequence) > max_length:
                longest_sequence = sequence
                max_length = len(sequence)

        return longest_sequence
    
    # Note: Might want to tokenize by summing over all n-grams form start to jump in entropy (Think stress & fast reading)
    def tok(self, *vectors: np.ndarray, zero_vector=False) -> List[np.ndarray]:
        """
        Segments a sequence of vectors using a greedy entropy-increase rule.
        Appends normalized MPv vectors to a_chain when entropy stops rising.
        """
        a_chain = []
        start = 0
        N = len(vectors)

        while start < N:
            entropy_prev = -1E-10 # Small negative (rather than 0.0) to prevent inf loops due to zero-vectors
            for x in range(start + 1, N + 1):
                window = vectors[start:x]
                entropy = np.sum(self.MPv(*window, normalize=False)) #;print("e = ",entropy);print("x=",x)

                if entropy <= entropy_prev:
                    a_vec = self.MPv(*vectors[start:x - 1], normalize=True)
                    if (not zero_vector) and (not a_vec@a_vec>0.0): None
                    else: 
                        a_chain.append(a_vec)
                    start = x-1
                    break
                else:
                    entropy_prev = entropy
            else: 
                # End of sequence — add final chunk
                a_vec = self.MPv(*vectors[start:N], normalize=True)
                if (not zero_vector) and (not a_vec@a_vec>0.0): None
                else: a_chain.append(a_vec)
                break

        return a_chain