# examples/ralang_demo.py

from ababot.Gvv import Gvv
from ababot.misc import print_learned

# Define the token basis
tokens = list("abcdefghijklmnopqrstuvwxyz")
print("tokens =", tokens)

# Initialize Gvv with zero learning rate
gvv = Gvv(d=len(tokens), xi=0.0, epsZ=[0.0] * 10)

# Populate projector tensors randomly (generative mode)
gvv.rand_grow(
    z_cut=0,
    epsZ=[0.9, 0.425, 0.3, 0.3, 0.3, 0.3, 0, 0, 0, 0],
    verbose=True
)

# Print the learned/generated projector shapes
for z in range(len(gvv.PPP())):
    print_learned(z, gvv.PPP(), tokens)

print("DONE!!!!!!!!!!!!!!!")

#SPDX-FileCopyrightText: © 2025 Paul Myles Eugenio <pamyeuge@iu.edu>
#SPDX-License-Identifier: BSD-3-Clause