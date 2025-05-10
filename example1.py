tokens = list("abcdefghijklmnopqrstuvwxyz")
print("tokens =", tokens)

# Define your source text
text = "This is a training example. Replace this with your full training corpus. Keep it short for now."
text = text.lower()
text = strip_special_tags(text)

text_chunk = 200
text_len = len(text)
text_start = 0
t_end = 1  # for now; increase for full-length batch processing

mP_alpha = []
m1_alpha = []

for t in range(t_end):
    start_time = time.time()

    # Take a chunk of the text
    # text_segment = text[text_start + text_chunk * t : text_start + text_chunk * (t + 1)]
    text_segment = text  # For now, just use whole text

    print(text_segment)

    # Encode as vectors
    v_text = map_encode(list(text_segment), tokens)

    # Train Gvv
    gvv = Gvv(d=len(tokens), xi=0.0001, epsZ=[0.0] * 10)
    gvv.train_all(vector_list=v_text, z_end=10, verbose=True)

    # Print learned projectors
    for z in range(len(gvv.PPP())):
        print_learned(z, gvv.PPP(), tokens)

    print("Training complete.")

    # Smooth projectors
    gvv.beta(); gvv.beta(); gvv.beta()
    gvv.make_Gr()

    print("Training time: {:.2f} sec".format(time.time() - start_time))

    P = gvv.PPP()

    # Replay + optional compression
    start_time = time.time()
    for alpha in range(100):
        context = gvv.replay()
        context_tokens = [vec2tok(x, tokens) for x in context]

        if len(context_tokens) <= 2:
            continue

        print("Replay context:", context_tokens)

        # Optional: build mPPPa structure from replayed context
        if False:  # <-- flip to True to activate
            da = 1
            xi_m = 0.1
            M = [init_g(da, P[z].shape[0]) for z in range(len(context) - 1)]
            M1 = 0 * a(da, 0)[:, None] @ 0 * map_encode(["a"], tokens)[0][None, :]

            for z in range(len(context) - 1):
                M[z] += xi_m * a(da, 0)[:, None] @ bind_ngrams(context_tokens, z + 2)[None, :]
            M1 += xi_m * a(da, 0)[:, None] @ bind_ngrams(context_tokens, 1)[None, :]

            mP = [compress_mPPP_z(M, P, z) for z in range(len(M))]

            mP_alpha.append(mP)
            m1_alpha.append(M1)

            print(f"Stored replay embedding #{len(mP_alpha)}")

    print("Replay time: {:.2f} sec".format(time.time() - start_time))

# Final embedding assembly
if mP_alpha:
    mP_alpha_init = [[m1_alpha[x]] + mP_alpha[x] for x in range(len(mP_alpha))]
    mPa = mPPPa(mP_alpha_init, deduplicate=True)


# Apply final projection transformations
gvv.beta()
gvv.make_Gr()
