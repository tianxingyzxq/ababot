#SPDX-FileCopyrightText: © 2025 Paul Myles Eugenio <pamyeuge@iu.edu>
#SPDX-License-Identifier: BSD-3-Clause

import numpy as np
from typing import List

# Redefine Gvv class with init and updated train/prep_data methods
class Gvv:
    def __init__(self, d: int, xi: float, epsZ: list):
        self.d = d
        self.xi = xi
        self.epsZ = epsZ

        self.G = []   # Correlators G[z]
        self.P = []   # Projectors P[z]
        self.Pr = []  # Regauged projectors Pr[z]
        self.Gr = []  # Left-gauged G[z]

        self.G.append(np.zeros((d, d)))  # Initialize G[0] for bigrams

    def train(self, z: int, vector_list: list):
        """
        Trains G[z] using vector_list as the source, calling prep_data to
        generate training pairs based on current projection depth z.
        """
        vector_pairs = self.prep_data(z, vector_list)

        for vL, vR in vector_pairs:
            self.G[z] = self.G[z] - self.xi * self.G[z] + self.xi * np.einsum('i,j', vL, vR)

        eps = self.epsZ[z] if z < len(self.epsZ) else 0.0
        self.G[z][self.G[z] <= eps] = 0

    def prep_data(self, z: int, vector_list: list) -> list:
        """
        Prepares training data for G[z] from a list of vectors.
        For z = 0 (n = 2), returns bigram pairs: [v1, v2], [v2, v3], ...
        For z > 0, uses chained projections to create latent-to-token pairs.
        """
        vLR_text = []

        if z == 0:
            vL_text = vector_list[:-1]
            vR_text = vector_list[1:]
            vLR_text = [[vL_text[i], vR_text[i]] for i in range(len(vL_text))]
        else:
            rank = z + 2
            for x in range(len(vector_list) - (rank - 1)):
                vv = np.einsum('i,j', vector_list[x], vector_list[x + 1])
                Pvv = np.einsum('aij,ij', self.P[0], vv)

                for p in range(1, z):
                    vv = np.einsum('a,j', Pvv, vector_list[x + 1 + p])
                    Pvv = np.einsum('Aaj,aj', self.P[p], vv)

                vLR_text.append([Pvv, vector_list[x + (rank - 1)]])

        return vLR_text

    def gaugeLeft(self, ZL, ZR, Gz):
        # Shifts gauge center of Gz to left by 1 (Keeps maximum product dim ~d^3)
        # e.g Gz~Vaba*Vba-->Vab*Va*Vba-->Vab*Vaba (Note:Gz doesn't need to be product state)
        #   ^ ZLeft=3-2=1 & ZRight=2-2=0
        vvv = np.einsum('Auj,Aa->uja', self.P[ZL], Gz)  # Vaba*Vba-->(Vab*Va)*Vba
        return np.einsum('mja,uja->um', self.Pr[ZR + 1], vvv)  # Vab*(Va*Vba)-->Vab*Vaba

    def gaugeRight(self, ZL, ZR, Gz):
        # Shifts gauge center of Gz to right by 1
        # e.g Gz~Vab*Vaba-->Vab*Va*Vba-->Vaba*Vba
        vvv = np.einsum('Aju,aA->aju', self.Pr[ZR], Gz)  # Vab*Vaba-->Vab*(Va*Vba)
        return np.einsum('maj,aju->mu', self.P[ZL + 1], vvv)  # (Vab*Va)*Vba-->Vaba*Vba

    def gaugeLeftFromRight(self, Z, Gz):
        # Starting from right-gauged object, fully gauges to left
        for x in range(0, Z):  # (ZL,ZR)=(Z-1,-1)-->(-1,Z-1)
            Gz = self.gaugeLeft(Z - 1 - x, -1 + x, Gz)
        return Gz

    def gaugeRightFromLeft(self, Z, Gz):
        # Starting from left-gauged object, fully gauges to right
        for x in range(0, Z):  # (ZL,ZR)=(-1,Z-1)-->(Z-1,-1)
            Gz = self.gaugeRight(-1 + x, Z - 1 - x, Gz)
        return Gz

    def smooth(self, z: int, output: bool = True):
        # G is by default right-gauged, e.g Vaba*Vb
        # This function modifies G by bringing it into left-gauge then back, "smoothing" it
        # Note: output=True prints before/after smoothing numbers.
        Gz = self.G[z]  # rank=Z+2
        if output:
            print("number non-zero elements before smoothing=", np.count_nonzero(self.G[z]))
        # Bring into left gauge:
        for x in range(0, z):  # (ZL,ZR)=(Z-1,-1)-->(-1,Z-1)
            Gz = self.gaugeLeft(z - 1 - x, -1 + x, Gz)
        # Return to right gauge:
        for x in range(0, z):  # (-1,Z-1)-->(Z-1,-1)
            Gz = self.gaugeRight(-1 + x, z - 1 - x, Gz)
        # Update G:
        self.G[z] = Gz
        if output:
            print("number non-zero elements after smoothing=", np.count_nonzero(self.G[z]))
            
    def projector(self, z: int):
        # Passed in as G===G[0],G[1],...
        # Z=rank-2, i.e G[Z]
        # Form projector from non-zero elements of G[Z]:
        P_list = []
        for y in range(len(self.G[z].transpose())):
            for x in range(len(self.G[z])):
                if np.abs(self.G[z][x, y]) > 0:  # np.abs(G[Z][y,x])>0:
                    P_temp = 0 * self.G[z]
                    P_temp[x, y] = 1  # P_temp[y,x]=1
                    P_list += [P_temp]
        d_rel = len(P_list)  # num of relevant (non-zero) elements of G[Z]
        # Form projector:
        P = sum([np.einsum('a,ij', self.one_hot(d_rel, x), P_list[x]) for x in range(d_rel)])
        return P

    def projector_regauged(self, z: int):
        # We generate Pr here as the projectors of Gr, but there are other methods.
        # If P has form: Vaba*(Vab*Va)
        # Then Pr has form: Vaba*(Va*Vba)
        Gz = self.gaugeLeftFromRight(z, self.G[z])  # Pr~sum(v*Gr) b/c P~sum(v*G)
        P_list = []
        for y in range(len(Gz.transpose())):
            for x in range(len(Gz)):
                if np.abs(Gz[x, y]) > 0:
                    P_temp = 0 * Gz
                    P_temp[x, y] = 1
                    P_list += [P_temp]
        d_rel = len(P_list)  # relevant dim
        # print("d_rel=",d_rel) #!
        # Form projector:
        Pr = sum([np.einsum('a,ij', self.one_hot(d_rel, x), P_list[x]) for x in range(d_rel)])
        return Pr

    @staticmethod
    def one_hot(d: int, i: int):
        v = np.zeros(d)
        v[i] = 1
        return v

    def train_2(self, vector_list: list, verbose: bool = True):
        """
        Train base level G[0] (i.e. bigrams, n=2) and initialize P[0] and Pr[0].
        """
        if verbose:
            print("Training z = 0 (n = 2)...")

        self.train(0, vector_list)
        P0 = self.projector(0)
        self.P.append(P0)
        self.Pr.append(P0)

        if verbose:
            print("P[0].shape =", P0.shape)
            print("End Z=0")
    
    def train_z(self, vector_list: list, z_start: int = 1, z_end: int = 10, verbose: bool = True):
        """
        Train the hierarchy from z_start to z_end (exclusive), or until no relevant n-grams remain.
        """
        for z in range(z_start, z_end):
            if verbose:
                print(f"Start Z = {z}")

            # Initialize new G[z]
            input_dim = self.P[z - 1].shape[0]
            self.G.append(np.zeros((input_dim, self.d)))

            # Train
            self.train(z, vector_list)

            # Smooth
            self.smooth(z)

            # Compute projector
            Pz = self.projector(z)
            self.P.append(Pz)

            # Check for termination
            if np.count_nonzero(Pz) == 0:
                if verbose:
                    print(f"P[{z}] = 0 (no relevant n-grams)")
                self.P = self.P[:-1]
                self.G = self.G[:-1]
                break

            # Regauge projector
            Prz = self.projector_regauged(z)
            self.Pr.append(Prz)

            if verbose:
                print(f"P[{z}].shape =", Pz.shape)
                
    def make_Gr(self):
        """
        Builds Gr from left-regauged G for left-to-right inference.
        """
        self.Gr = [self.G[0]]
        self.Gr += [self.gaugeLeftFromRight(z, self.G[z]) for z in range(1, len(self.G))]

    def train_all(self, vector_list: list, z_end: int = 10, verbose: bool = True):
        """
        Train full hierarchy starting from z = 0 up to z_end (or early stop).
        """
        self.train_2(vector_list, verbose=verbose)
        self.train_z(vector_list, z_end=z_end, verbose=verbose)

    def beta(self):
        """
        Rescales G and Gr to bias longer correlations during inference.
        """
        self.G = [(10) ** z * self.G[z] for z in range(len(self.G))]
        if self.Gr:
            self.Gr = [(10) ** z * self.Gr[z] for z in range(len(self.Gr))]

    def unbeta(self):
        """
        Reverses beta rescaling of G and Gr.
        """
        self.G = [self.G[z] / (10) ** z for z in range(len(self.G))]
        if self.Gr:
            self.Gr = [self.Gr[z] / (10) ** z for z in range(len(self.Gr))]
            
    def Pz(self, z: int):
        """
        Returns the projector P[z].
        """
        return self.P[z]

    def Pn(self, n: int):
        """
        Returns the projector corresponding to n, where n = z + 2.
        """
        z = n - 2
        return self.P[z]

    def PPP(self) -> list:
        """
        Returns the full list of projectors P.
        """
        return self.P
    
    def pack(self, v_list: list) -> np.ndarray:
        """
        [Va,Vb,Va] --> Vaba
        Compresses a list of vectors into a higher-order feature vector using projectors P.
        """
        lx = len(v_list)

        if lx < 2:
            raise ValueError("Input list must contain at least two vectors.")

        Pvv = np.einsum('ajk,j,k', self.P[0], v_list[0], v_list[1])
        for x in range(1, lx - 1):
            if x >= len(self.P):
                Pvv = np.zeros(self.d)  # If longer than longest learned correlation --> returns scalar 0.
                break
            else:
                Pvv = np.einsum('Aaj,a,j', self.P[x], Pvv, v_list[x + 1])
        return Pvv

    def isSmooth(self, v_list: list) -> float:
        """
        Checks if v_list is smooth by computing pack(v_list) @ pack(v_list)
        """
        packed = self.pack(v_list)
        return np.dot(packed, packed)

    def unpack(self, vZ: tuple) -> list:
        """
        "unpack" takes Vaba -> [Va,Vb,Va]
        Takes input vZ ~ [Z, v_compressed]
        Outputs list of Z=-1 (rank=1) vectors
        Does SVD decomposition: e.g., Vaba -> P(Vaba) = Vab * Va -> SVD(Vab * Va) = [Vab, Va]
        """
        Z, v_compressed = vZ
        vector_list = []

        if Z == -1:  # If 1-point
            vector_list.append(v_compressed)
            return vector_list

        Pv = np.einsum('Aaj,A', self.P[Z], v_compressed)

        for z in range(Z, -1, -1):
            if z < Z:
                # Project compressed vector:
                Pv = np.einsum('Aaj,A', self.P[z], Vrem)

            # SVD(Vab * Va) = A D B, where Vab = A D and D B = Va
            A, D, B = np.linalg.svd(Pv, full_matrices=False)

            DB = np.einsum('n,nk', D, B)
            AD = np.einsum('n,an', D, A)

            Vrem = AD  # The remaining vector passed to next step...
            vector_list.append(DB)

            if z == 0:  # For final step ~ Va * Vb -> [Va, Vb]
                vector_list.append(Vrem)
                vector_list = vector_list[::-1]  # Reverse token order ~ [c, b, a] -> [a, b, c]

        return vector_list
    
    def rand_grow(self, z_cut: int, epsZ: list = None, verbose: bool = True):
        """
        Reinitializes and regrows G, P, Pr (and optionally Gr) from z_cut onward using random values.
        Keeps structure below z_cut intact. If z_cut=2, grows random graph.

        Args:
            z_cut (int): Relearning starts from this z value.
            epsZ (list, optional): Overrides the instance's epsZ thresholds for regrowth.
            verbose (bool): Whether to print progress info.
        """
        if epsZ is None:
            epsZ = self.epsZ

        # Truncate all relevant structures at z_cut
        self.G = self.G[:z_cut]
        self.P = self.P[:z_cut]
        self.Pr = self.Pr[:z_cut]
        if self.Gr:
            self.Gr = self.Gr[:z_cut]

        if verbose:
            print(f"Random regrowth starting from Z = {z_cut}")

        # Special case: start from scratch
        if z_cut == 0:
            G0 = np.random.rand(self.d, self.d)
            threshold = epsZ[0] if len(epsZ) > 0 else 0.0
            G0[G0 <= threshold] = 0
            self.G.append(G0)
            P0 = self.projector(0)
            self.P.append(P0)
            self.Pr.append(P0)
            if verbose:
                print("P[0].shape =", P0.shape)
                print("End Z=0")
            start_z = 1
        else:
            start_z = z_cut

        for z in range(start_z, len(epsZ)):
            if verbose:
                print(f"Start Z = {z}")

            input_dim = self.P[z - 1].shape[0]
            Gz = np.random.rand(input_dim, self.d)
            threshold = epsZ[z] if z < len(epsZ) else 0.0
            Gz[Gz <= threshold] = 0
            self.G.append(Gz)

            self.smooth(z)

            Pz = self.projector(z)
            self.P.append(Pz)

            if np.count_nonzero(Pz) == 0:
                if verbose:
                    print(f"P[{z}] = 0 (no relevant n-grams)")
                self.P = self.P[:-1]
                self.G = self.G[:-1]
                break

            Prz = self.projector_regauged(z)
            self.Pr.append(Prz)

            if verbose:
                print(f"P[{z}].shape = {Pz.shape}")
                
    def Gvx_OLD(self, vector_list: list) -> np.ndarray:
        """
        Performs inference to generate a next-token vector given a list of context vectors.
        Constructs v_next,j = G^{(2)}_{j',j} * v_last_j' + sum_{n>2} G^{(n)}_{\mu_{n-1},j} * v^{(n-1)}_{\mu_{n-1}}
        using context projections via P-chains.
        """
        num_vectors = len(vector_list)
        v_next = np.einsum('ij,i->j', self.G[0], vector_list[-1])  # G^{(2)}_{j',j} * v_last_j'

        max_n = min(len(self.G)+1, num_vectors + 1)
        for n in range(3, max_n+1):  # <-- safe range
            z = n - 2
            chain = self.P[:z]
            intermediate = np.einsum('aij,i,j->a', chain[0],
                                     vector_list[-n], vector_list[-n + 1])
            for i in range(1, z):
                intermediate = np.einsum('a,j->aj', intermediate, vector_list[-n + 1 + i])
                intermediate = np.einsum('Aaj,aj->A', chain[i], intermediate)
            v_next += np.einsum('aj,a->j', self.G[z], intermediate)
        return v_next
    
    def Gvx(self, vector_list: list) -> np.ndarray:
        """
        Performs inference to generate a next-token vector given a list of context vectors.
        Constructs v_next,j = G^{(2)}_{j',j} * v_last_j' + sum_{n>2} G^{(n)}_{\mu_{n-1},j} * v^{(n-1)}_{\mu_{n-1}}
        using context projections via P-chains.
        """
        num_vectors = len(vector_list)
        v_right = np.einsum('jk,j->k', self.G[0], vector_list[-1])  # G[0] * vN

        # Build higher-order contributions using pack
        max_depth = min(len(self.G), num_vectors)
        for x in range(2, max_depth + 1):
            packed = self.pack(vector_list[-x:])  # Pack the last x vectors
            v_right += np.einsum('aj,a->j', self.G[x - 1], packed)  # G[x-1] * packed

        return v_right
    
    #! NEED to TEST -- Check the loop bounds for Gxv & Gvx !!!
    def Gxv(self, vector_list: list) -> np.ndarray:
        """
        Determines the superposition for the left-most token (v0) given the context vectors [v1, v2, ..., vN].
        Similar to Gvx but uses regauged projectors Pr and Gr tensors to build leftward prediction.
        """
        num_vectors = len(vector_list)
        v_left = np.einsum('jk,k->j', self.Gr[0], vector_list[0])  # Gr[0] * v1

        # Build higher-order contributions from x = 2 up to min(len(Gr)+1, num_vectors)
        max_x = min(len(self.Gr)+1, num_vectors + 1)
        for x in range(2, max_x):
            packed = self.pack(vector_list[:x])
            v_left += np.einsum('ja,a->j', self.Gr[x - 1], packed)  # Gr[x-1] * packed

        return v_left

    def measure(self, vec: np.ndarray, prob_func=lambda v: v / np.sum(v)) -> int:
        """
        Normalize the vector and sample an index according to a probability distribution.
        Default: normalized linear proportion.
        Falls back to uniform distribution if all probabilities are zero.
        """
        prob = prob_func(np.clip(vec, a_min=0, a_max=None))
        total = np.sum(prob)

        if total > 0:
            prob /= total
        else:
            # Optional: debug message
            # print("Warning: zero probability vector encountered. Using uniform distribution.")
            prob = np.ones_like(prob) / len(prob)

        return np.random.choice(len(prob), p=prob)
    
    def replay(self) -> list:
        """
        Autoregressively generates a smooth sequence of vectors.
        Starts from a random one-hot seed vector.
        After inferring the next vector, uses measure() to sample a one-hot vector.
        """
        # Random seed vector (one-hot)
        rand_index = np.random.choice(self.d)
        seed_vector = self.one_hot(self.d, rand_index)
        context = [seed_vector]

        # Rightward growth
        while True:
            next_vec_superposition = self.Gvx(context)
            next_vec = self.one_hot(self.d, self.measure(next_vec_superposition))
            if self.isSmooth(context + [next_vec]) > 0:
                context.append(next_vec)
            else:
                break

        # Leftward growth
        while True:
            prev_vec_superposition = self.Gxv(context)
            prev_vec = self.one_hot(self.d, self.measure(prev_vec_superposition))
            if self.isSmooth([prev_vec] + context) > 0:
                context = [prev_vec] + context
            else:
                break

        return context

    def replay_blur(self) -> list:
        """
        Autoregressively generates a smooth sequence of vectors.
        Starts from a random one-hot seed vector.
        Unlike replay(), this method keeps the superposition vectors (no sampling).
        """
        # Random seed vector (one-hot)
        rand_index = np.random.choice(self.d)
        seed_vector = self.one_hot(self.d, rand_index)
        context = [seed_vector]

        # Rightward growth
        while True:
            next_vec = self.Gvx(context)
            if self.isSmooth(context + [next_vec]) > 0:
                context.append(next_vec)
            else:
                break

        # Leftward growth
        while True:
            prev_vec = self.Gxv(context)
            if self.isSmooth([prev_vec] + context) > 0:
                context = [prev_vec] + context
            else:
                break

        return context


##
## The mPPP, mPPPa, and helper functions not included here (see ababot_main). ##
##