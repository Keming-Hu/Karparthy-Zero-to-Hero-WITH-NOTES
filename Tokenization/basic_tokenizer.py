#Write the BasicTokenizer class, with the following three core functions:

#def train(self, text, vocab_size, verbose=False)
#def encode(self, text)
#def decode(self, ids)
#Train your tokenizer on whatever text you like and visualize the merged tokens. 
#Do they look reasonable? One default test you may wish to use is the text file tests/taylorswift.txt.

import tiktoken
import regex as re
import os

class BasicTokenizer:

    def __init__(self):
        self.merges = {}
        #self.inv_merges = {}
        self.vocab = [bytes([i]) for i in range(256)] #maintain a vocabulary token_int-> utf-8_str
        self.token_num= 255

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
        tokens = list(map(int,text.encode("utf-8"))) #str-> 8-bit int

        while(self.token_num<=vocab_size):
            #if self.token_num%5==0: print(len(tokens))
            self.token_num+=1
            counts = {}
            for pair in zip(tokens, tokens[1:]): 
                counts[pair] = counts.get(pair, 0) + 1 #dict(int_pair -> int)
            p = max(counts, key=counts.get) #get the pair with top count

            self.merges[p] = self.token_num # record in bpe vocab
            self.vocab.append(self.vocab[p[0]]+self.vocab[p[1]])
  
            tokens = self.merge_pair(tokens,p,self.token_num) #replacing a single pair across all tokens
        #end outer while-loop, finish all operations on the current token_num
        #all info stored in 'merges'. 
        #self.inv_merges = {v:u for (u,v) in self.merges.items()}
        
    def encoder(self, text):
        tokens = list(map(int,text.encode("utf-8"))) #str-> 8-bit int
        while len(tokens)>=2:
            paired_tokens = [(i,j) for (i,j) in zip(tokens, tokens[1:])] #get pairs
            #find the pair with the highest priority in 'merges'
            top_pair = min (paired_tokens, key = lambda p: self.merges.get(p, float('inf'))) #min index, fall back at inf
            if top_pair not in self.merges:
                #all pair in merges have been traversed. encoding done
                break
            tokens = self.merge_pair(tokens,top_pair,self.merges[top_pair])
        return tokens

    def decoder(self, ids):
        tokens = b"".join([self.vocab[i] for i in ids])
        return tokens.decode('utf-8')
    
if __name__=="__main__":
    with open('taylorswift.txt', 'r') as f:
        text = f.read()
    Tokenizer = BasicTokenizer()
    Tokenizer.train(text,600)

    temp = Tokenizer.encoder("I've just said 123456???")
    print(temp)
    for token in temp:
        print(Tokenizer.vocab[token])
    print(Tokenizer.decoder(temp))
    #print(Tokenizer.merges)
    #for i in range(Tokenizer.token_num):
        #print(i, Tokenizer.vocab[i].decode('utf-8',errors="replace"))
