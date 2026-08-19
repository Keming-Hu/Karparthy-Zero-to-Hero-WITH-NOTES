#Write the BasicTokenizer class, with the following three core functions:

#def train(self, text, vocab_size, verbose=False)
#def encode(self, text)
#def decode(self, ids)
#Train your tokenizer on whatever text you like and visualize the merged tokens. 
#Do they look reasonable? One default test you may wish to use is the text file tests/taylorswift.txt.

import tiktoken
import regex as re
import os



class RegexTokenizer:

    def __init__(self):
        self.merges = {}
        #self.inv_merges = {}
        self.vocab = [bytes([i]) for i in range(256)] #maintain a vocabulary token_int-> utf-8_str
        self.token_num= 255
        self.GPT4_SPLIT_PATTERN = r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""

    def merge_pair(self, tokens, p, p_token):
        #function: take in the current token seq, the pair needs to be merged, merge every pair found in seq
        ret = []
        ind = 0
        while ind<len(tokens):
            if ind<len(tokens)-1 and (tokens[ind],tokens[ind+1]) == p:
                ind+=1 #skip
                ret.append(p_token)#replace with new token number
            else:
                ret.append(tokens[ind]) #append if matching fails
            ind+=1
        return ret

    def train(self, text, vocab_size, verbose=False):
        pat = re.compile(self.GPT4_SPLIT_PATTERN)
        words = re.findall(pat,text)

        tokens = [list(map(int,word.encode("utf-8"))) for word in words ] #str-> 8-bit int
        

        while(self.token_num<=vocab_size):
            self.token_num+=1

            counts = {}
            for word in tokens:   #traverse through all splits in 'tokens'
                for pair in zip(word, word[1:]): 
                    counts[pair] = counts.get(pair, 0) + 1 #dict(int_pair -> int)

            p = max(counts, key=counts.get) #get the pair with top count

            self.merges[p] = self.token_num # record in bpe vocab
            self.vocab.append(self.vocab[p[0]]+self.vocab[p[1]])
  
            tokens = [self.merge_pair(word,p,self.token_num) for word in tokens]#replacing a single pair across all tokens
        #end outer while-loop, finish all operations on the current token_num
        #all info stored in 'merges'. 
        #self.inv_merges = {v:u for (u,v) in self.merges.items()}
        
    def encoder(self, text):
        pat = re.compile(self.GPT4_SPLIT_PATTERN)
        words = re.findall(pat,text)
        #print(words)
        tokens = [list(map(int,word.encode("utf-8"))) for word in words ] #str-> 8-bit int lists
        

        print(tokens)
        cnt =0
        while True:
            cnt+=1
            paired_tokens = [(i,j) for word in tokens for (i,j) in zip(word, word[1:])] #get pairs
            #print(paired_tokens)
            if len(paired_tokens)==0:
                print("paired_tokens failure")
                break

            #find the pair with the highest priority in 'merges'
            top_pair = min (paired_tokens, key = lambda p: self.merges.get(p, float('inf'))) #min index, fall back at inf
           
            print(top_pair)

            if top_pair not in self.merges:
                break
            tokens = [self.merge_pair(word,top_pair,self.merges[top_pair]) for word in tokens]
            

        return [token for word in tokens for token in word]

    def decoder(self, ids):
        tokens = b"".join([self.vocab[i] for i in ids])
        return tokens.decode('utf-8',errors="replace")
    


def bpe(mergeable_ranks, token, max_rank):
    # helper function used in get_gpt4_merges() to reconstruct the merge forest
    parts = [bytes([b]) for b in token]
    while True:
        min_idx = None
        min_rank = None
        for i, pair in enumerate(zip(parts[:-1], parts[1:])):
            rank = mergeable_ranks.get(pair[0] + pair[1])
            if rank is not None and (min_rank is None or rank < min_rank):
                min_idx = i
                min_rank = rank
        if min_rank is None or (max_rank is not None and min_rank >= max_rank):
            break
        assert min_idx is not None
        parts = parts[:min_idx] + [parts[min_idx] + parts[min_idx + 1]] + parts[min_idx + 2:]
    return parts

def recover_merges(mergeable_ranks):
    # the `merges` are already the byte sequences in their merged state.
    # so we have to recover the original pairings. We can do this by doing
    # a small BPE training run on all the tokens, in their order.
    # also see https://github.com/openai/tiktoken/issues/60
    # also see https://github.com/karpathy/minbpe/issues/11#issuecomment-1950805306
    merges = {}
    for token, rank in mergeable_ranks.items():
        if len(token) == 1:
            continue # skip raw bytes
        pair = tuple(bpe(mergeable_ranks, token, max_rank=rank))
        assert len(pair) == 2
        # recover the integer ranks of the pair
        ix0 = mergeable_ranks[pair[0]]
        ix1 = mergeable_ranks[pair[1]]
        merges[(ix0, ix1)] = rank

    return merges
    
if __name__=="__main__":
    """
    with open('taylorswift.txt', 'r') as f:
        text = f.read()
    Tokenizer = RegexTokenizer()
    Tokenizer.train(text,600)

    temp = Tokenizer.encoder("I've just said 123456???")
    print(temp)
    #for token in temp:
    #    print(Tokenizer.vocab[token])
    print(Tokenizer.decoder(temp))
    #print(Tokenizer.merges)
    #for i in range(Tokenizer.token_num):
        #print(i, Tokenizer.vocab[i].decode('utf-8',errors="replace"))

    # match this
    """
    Tokenizer=RegexTokenizer()
    enc = tiktoken.get_encoding("cl100k_base") # this is the GPT-4 tokenizer
    Tokenizer.merges=recover_merges(enc._mergeable_ranks) #pair->int
    
    print(Tokenizer.merges[149,136],"??????")
    Tokenizer.vocab={v:u for (u,v) in enc._mergeable_ranks.items()} #int->b''

    ids = enc.encode("hello world!!!? (안녕하세요!) lol123 😉")
    print(ids)
    for i in ids:
        print(Tokenizer.vocab[i])
    my_ids= Tokenizer.encoder("hello world!!!? (안녕하세요!) lol123 😉")
    print(my_ids)
    text = enc.decode(ids) # get the same text back
    print(text)
    my_text = Tokenizer.decoder(my_ids)
    print(my_text)
    print(ids==my_ids,text==my_text)
