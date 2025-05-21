#SPDX-FileCopyrightText: © 2025 Paul Myles Eugenio <pamyeuge@iu.edu>
#SPDX-License-Identifier: BSD-3-Clause

## Gvv replay listener class (amv) ##
## Gvv replay listener class (amv) ##
import numpy as np

class amv:
    def __init__(self, gvv, a_vec, xi_m=0.01, T=0.000000001):
        """
        Listener object that binds a fixed external vector a to the smooth features
        replayed by a Gvv object, and updates long-term memory m^{(n)}.
        
        Args:
            gvv   : trained Gvv object
            a_vec : external vector a_α of shape (d_a,)
            xi_m  : learning rate for Hebbian updates
            T     : temperature for softmax smoothing (if not measuring)
        """
        self.gvv = gvv
        self.a = a_vec              # external probe vector (shape: d_a)
        self.xi_m = xi_m            # learning rate
        self.T = T                  # temperature for softmax
        self.Ma = []                # list of [m1, m2, ..., mN] from each replay run

    def init_m_tensors(self):
        """
        Initialize an empty list of memory tensors m^{(n)} for all available n.
        Returns:
            m_list: list of m_n, one for each depth n ≥ 1
        """
        d_a = self.a.shape[0]
        dims = [self.gvv.d]  # m1 shape = (d_a, d)
        dims += [P.shape[0] for P in self.gvv.P]  # P[z] has shape (d_n, ..., ...)

        m_list = [np.zeros((d_a, dim_n)) for dim_n in dims]
        return m_list

    def softmax(self, x):
        """Numerically stable softmax with temperature T."""
        x = x / self.T
        x = x - np.max(x)
        e_x = np.exp(x)
        return e_x / np.sum(e_x)

    def replay(self, measure=True, min_length=3, max_tries=20):
        """
        Perform a full (bidirectional) replay run from Gvv.
    
        Grows context both rightward (via Gvx) and leftward (via Gxv),
        updating m^{(n)} with a ⊗ v or a ⊗ \tilde{v}^{(n)} for every accepted step.
    
        Only appends m to self.Ma if total replayed sequence has at least min_length tokens.
    
        Args:
            measure (bool): If True, collapse predicted vector via Gvv.measure().
            min_length (int): Minimum required context length to keep replay.
            max_tries (int): Max retries to find a usable replay.
        """
        for attempt in range(max_tries):
            # Step 0: Random seed
            seed_index = np.random.choice(self.gvv.d)
            seed = self.gvv.one_hot(self.gvv.d, seed_index)
            ctx = [seed]
    
            m = self.init_m_tensors() # Init fresh m
            m[0] = (1 - self.xi_m) * m[0] + self.xi_m * np.outer(self.a, seed) # Bind seed token
    
            ### →→→ RIGHTWARD INFERENCE
            while True:
                v_super = self.gvv.Gvx(ctx)
                v_soft = self.softmax(v_super)
    
                v_next = (
                    self.gvv.one_hot(self.gvv.d, self.gvv.measure(v_soft))
                    if measure else v_soft
                )
    
                new_ctx = ctx + [v_next]
                if self.gvv.isSmooth(new_ctx) <= 0:
                    break
    
                # Update m tensors before committing
                m[0] = (1 - self.xi_m) * m[0] + self.xi_m * np.outer(self.a, v_next)
    
                for n in range(2, len(m) + 1):
                    if len(new_ctx) < n:
                        continue
                    v_proj = self.gvv.pack(new_ctx[-n:])
                    m[n - 1] = (1 - self.xi_m) * m[n - 1] + self.xi_m * np.outer(self.a, v_proj)
    
                ctx = new_ctx  # accept
            ### ←←← LEFTWARD INFERENCE
            while True:
                v_super = self.gvv.Gxv(ctx)
                v_soft = self.softmax(v_super)
    
                v_prev = (
                    self.gvv.one_hot(self.gvv.d, self.gvv.measure(v_soft))
                    if measure else v_soft
                )
    
                new_ctx = [v_prev] + ctx
                if self.gvv.isSmooth(new_ctx) <= 0:
                    break
    
                # Update m tensors before committing
                m[0] = (1 - self.xi_m) * m[0] + self.xi_m * np.outer(self.a, v_prev)
    
                for n in range(2, len(m) + 1):
                    if len(new_ctx) < n:
                        continue
                    v_proj = self.gvv.pack(new_ctx[:n])
                    m[n - 1] = (1 - self.xi_m) * m[n - 1] + self.xi_m * np.outer(self.a, v_proj)
    
                ctx = new_ctx  # accept
    
            ### Final check
            if len(ctx) >= min_length:
                self.Ma.append(m)
                return
    
        # No valid replay found
        # print(f"Warning: replay aborted after {max_tries} attempts.")
        

    def as_mv(self, compress_mPPP_z, verbose=True):
        """
        Converts this trained amv listener into mv-ready format.
    
        Returns:
            List of compressed embedding memories, each of the form:
            [P2, ..., Pn, m_n]
        """
        formatted_all = []
    
        for m in self.Ma:
            m1 = m[0]
            M_rest = m[1:]
            formatted = [[m1]]
    
            for z, m_z in enumerate(M_rest):
                if np.sum(m_z) == 0:
                    break  # truncate at first all-zero m^{(n)}
                compressed = compress_mPPP_z(M_rest, self.gvv.P, z)
                formatted.append(compressed)
    
            if verbose:
                print("Compressed format:")
                for n, group in enumerate(formatted):
                    print(f"  n = {n+1}: {[x.shape for x in group[::-1]]}")
    
            formatted_all.append(formatted)
    
        # Flatten out all the compressed representations
        return [entry for formatted in formatted_all for entry in [formatted]]

