# Misc function definitions. These functions may depend on a "tokens" list.
#SPDX-FileCopyrightText: © 2025 Paul Myles Eugenio <pamyeuge@iu.edu>
#SPDX-License-Identifier: BSD-3-Clause

#tokens = ['a','b','c','d','e','f','g','h','i','j','k','l','m','n','o','p','q','r','s','t','u','v','w','x','y','z']
#print("tokens=",tokens)
#def Tok(x): return map_encode(x,tokens)

import numpy as np

import re
def strip_special_tags(text):
    # Replace actual newline characters (\n, \r)
    cleaned_text = text.replace('\n', ' ').replace('\r', ' ')
    # Return the cleaned text
    return cleaned_text
#strip_special_tags("bla\nbla")
def unique_words(text):
    words = text.split()  # split the string by spaces
    unique = list(set(words))  # get unique words using a set
    return unique
def unique_words_string(text):
    words = text.split()
    unique = list(set(words))
    return ' '.join(unique)
def learned(Z,P,tokens): # Unpacks compound tokens into basis tokens (for printing n-grams learned in G)
# Give a one-hot vector, e.g Vaba, and decompose it via SVD's
# Vaba -> P(Vaba)=Vab*Va -> SVD(Vab*Va)=[Vab,Va]
    word_list = []
    for x in range(P[Z].shape[0]): # Loop over all one-hot vectors at scale Z
        token_list = []
        Pv = np.einsum('Aaj,A',P[Z],one_hot(P[Z].shape[0],x))
        for z in range(Z,-1,-1):
            if z<Z:
            # Project one-hot rep of compressed vector:
                Pv = np.einsum('Aaj,A',P[z],Vrem)
            # SVD(Vab*Va)=ADB, where Vab=AD & DB=Va
            A,D,B = np.linalg.svd(Pv, full_matrices=False)
            DB = np.abs(np.round(np.einsum('n,nk',D,B)))
            AD = np.abs(np.round(np.einsum('n,an',D,A)))
            Vrem = AD # The remaining vector passed to next step...
            token_list += [vec2tok(DB,tokens)]
            if z==0: # For final step ~ Va*Vb->[Va,Vb]
                token_list += [vec2tok(Vrem,tokens)] #^ Gets Va
                token_list = [token_list[x] for x in range(len(token_list)-1,-1,-1)] # Reverse token order ~ [c,b,a]->[a,b,c]
        word_list += [token_list]
    word_list = [''.join(x) for x in word_list] # converts ['a','b','a']-->"aba"
    #print(word_list)
    return word_list
def print_learned(Z,P,tokens): # SLOW! & Memory hog...
    print(learned(Z,P,tokens))
def encode(token, tokens):
# Maps token to 1-hot vector of dim d=len(tokens)
    word = token # Passed as string, e.g "a"
    vocabulary = tokens
    vector = np.zeros(len(vocabulary))
    try:
        index = vocabulary.index(word)
        vector[index] = 1
    except ValueError: # Default value is 0-vector
        1+1 #<-do nothing
    return vector
def map_encode(token_list,tokens):
# Same as encode excpet acts on list of characters ["a","b",...]
    # Create vocabulary
    vocabulary = tokens
    vocabulary.sort()
    # Map words to one-hot vectors
    one_hot_vectors = [encode(token, vocabulary) for token in token_list]
    return one_hot_vectors
def one_hot(d,x):
    vec = np.zeros(d)
    vec[x] = 1.
    return vec
def vec2tok(vec,tokens): # Takes vector representation to string (fast).
# Note: "rtoken_index" is reverse dic {0:'a',1:'b',2:'c',...,25:'z'}
    rtoken_index = {v:k for (k,v) in zip(tokens,[x for x in range(len(tokens))])}
    # "rtoken_index" is reverse dic {0:'a',1:'b',2:'c',...,25:'z'}
    tir = rtoken_index # shorthand
    ####
    if vec@vec==0: # if zero vector
        return "O" # "null"
    # Make key_vec=[0,1,...,25] for tokenset ['a','b',...,'z']:
    key_vec = np.array([x for x in range(len(rtoken_index))])
    # then products key=(key_vec).(vec) to get the key:
    key = np.einsum('j,j',key_vec,vec)
    # "rtoken_index" is reverse dic {0:'a',1:'b',2:'c',...,25:'z'}:
    return rtoken_index[key] # token as string, e.g "a"