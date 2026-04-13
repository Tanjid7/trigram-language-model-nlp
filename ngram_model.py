import nltk
import math
import random
from collections import defaultdict, Counter
nltk.download ('punkt')
nltk.download('gutenberg')
from nltk.corpus import gutenberg
raw_text = gutenberg.raw('shakespeare-caesar.txt')


def preprocess(text: str) ->  list[str]:
    
    words = nltk.word_tokenize(text)

    lower = [word.lower() for word in words]

    clean = [word for word in lower if word.isalpha()]

    return clean



def build_trigram_model (tokens: list[str] ) -> dict:
    
    trigram_counts = defaultdict(Counter)
    
    for i in range ( len (tokens) - 2):
        
        a = tokens[i]
        b = tokens[i+1]
        c = tokens[i+2]
        
        trigram_counts[(a, b)][c] += 1
    
    clean_counts = {k: dict(v) for k, v in trigram_counts.items()}
        
    return clean_counts


def laplace_smoothing (trigram_counts : dict , vocab_Size: int ) -> dict :
    smoothed_probs = defaultdict(dict)

    for ctx in trigram_counts :
        ctx_total = sum ( trigram_counts [ ctx].values())

        for word in trigram_counts[ctx] :
            cnt = trigram_counts [ ctx][word]

            prob = (cnt+1) / (ctx_total + vocab_Size)

            smoothed_probs [ ctx][word] = prob

    
    return smoothed_probs



def generate_text (seed: list[str] , smoothed_probs: dict , vocab : list[str] , num_words: int = 30) -> str :
    gen = seed.copy()

    while len (gen) < num_words:
        ctx = (gen[-2] , gen[-1])

        if ctx in smoothed_probs: 
            nxt = max ( smoothed_probs [ctx] , key = smoothed_probs [ctx].get)
        else :
            nxt = random.choice(vocab)

        
        gen.append(nxt)

    end = " ".join(gen)


    return end


def compute_perplexity ( test_tokens : list[str] , smoothed_probs : dict , vocab_size : int ) -> float :
    
    n = len(test_tokens) -2 
    
    sum_log = 0 

    ep = 1e-10

    for i in range (len(test_tokens) -2 ):
        
        ctx = (test_tokens[i] , test_tokens[i+1])
        word = test_tokens[i+2]

        if ctx in smoothed_probs and word in smoothed_probs [ctx] :
            prob = smoothed_probs[ctx][word]
        
        else :
            prob = 1/ vocab_size
        
        prob = max(prob, ep)
        sum_log += math.log (prob + ep)

    perplexity = math.exp(-sum_log / n)

    return perplexity
  
tokens = preprocess(raw_text)

vocab = list( set ( tokens))

vocab_size = len(vocab)

print("=== Preprocessing ===")
print(f"Vocabulary size: {vocab_size}")
print(f"Total tokens:    { len(tokens)}")

trigram_counts =  build_trigram_model ( tokens)


smoothed_probs =  laplace_smoothing ( trigram_counts, vocab_size )


seed = ['the', 'king']

generated_story = generate_text ( seed, smoothed_probs, vocab,  30)

print("\n=== Text Generation (Laplace Smoothing) ===")
print("Seed: the king")
print(f"Generated: { generated_story}")


test_sentence =  "the king is dead"
test_tokens = preprocess( test_sentence)

perplexity = compute_perplexity( test_tokens,  smoothed_probs, vocab_size)

print("\n=== Perplexity ===")
print("Test sentence: 'the king is dead'")
print(f"Perplexity: { perplexity}")



#bonus part

def build_unigram_model (tokens: list[str]) -> dict :
    unigram_counts = Counter(tokens)

    return unigram_counts


def build_bigram_model ( tokens: list[str]) -> dict :
    
    bigram_counts = defaultdict(Counter)

    for i in range (len(tokens) -1) :
        a = tokens[i]
        b = tokens[i+1]

        bigram_counts[a][b] += 1

    clean_counts = {k: dict(v) for k, v in bigram_counts.items()}

    return clean_counts
