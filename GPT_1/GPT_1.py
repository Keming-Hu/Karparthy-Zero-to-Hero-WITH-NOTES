import torch
import torch.nn as nn
from torch.nn import functional as F

# hyperparameters
batch_size = 64 # how many independent sequences will we process in parallel?
block_size = 256 # what is the maximum context length for predictions?
max_iters = 5000
eval_interval = 500
learning_rate = 3e-4
device = 'mps' if torch.mps.is_available() else 'cpu'
eval_iters = 200
n_embd=384
n_head=6
n_layer=6
dropout=0.2 #20% of neurons are shutdown every forward/backward pass.
# ------------

#rand seed
torch.manual_seed(1337)

#loading
with open('input.txt', 'r', encoding='utf-8') as f:
    text = f.read()
chars = sorted(list(set(text)))
vocab_size = len(chars)

#tokenization
stoi = { ch:i for i,ch in enumerate(chars) }
itos = { i:ch for i,ch in enumerate(chars) }
encode = lambda s: [stoi[c] for c in s] # encoder: take a string, output a list of integers
decode = lambda l: ''.join([itos[i] for i in l]) # decoder: take a list of integers, output a string

# Train and test splits
data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9*len(data)) # first 90% will be train, rest val
train_data = data[:n]
val_data = data[n:]

# batching
def get_batch(split):
    # generate a small batch of data of inputs x and targets y
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    x, y = x.to(device), y.to(device)
    return x, y

@torch.no_grad()
def estimate_loss():  #check the mean loss through the training process
    out = {}
    model.eval()   #pay attention to the eval/train state of the model; layers like BatchNorm behaves differently.
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = model(X, Y) 
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

class BigramLanguageModel(nn.Module):

    def __init__(self):
        super().__init__()
        # each token directly reads off the logits for the next token from a lookup table, one->next
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd,n_head) for _ in range(n_layer)])  #* means unpacking the list. ** unpacks the dictionary.
        self.ln_f = nn.LayerNorm(n_embd)
        #feedforward layer after attention does computation that allows tokens to interpret the conversation info independently.
        self.lm_head=nn.Linear(n_embd,vocab_size)

    def forward(self, idx, targets=None):
        B,T=idx.shape
        # idx(x) and targets(y) are both (B,T) tensor of integers
        tok_emb = self.token_embedding_table(idx) # (B,T,C)
        pos_emb = self.position_embedding_table(torch.arange(T, device=device)) # (T,C)
        x = tok_emb + pos_emb
        x = self.blocks(x)
        logits = self.lm_head(self.ln_f(x)) #(B,T,vocab_size)


        if targets is None:  #inference mode
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx, max_new_tokens):
        # idx is (B, T) array of indices in the current context
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:] 
            #idx_cond is used for limiting the context length, so that the positional encoding's scope is not exceeded.
            logits, loss = self(idx_cond) 
            logits = logits[:, -1, :] # becomes (B, C)
            probs = F.softmax(logits, dim=-1) # (B, C)
            idx_next = torch.multinomial(probs, num_samples=1) # (B, 1)
            idx = torch.cat((idx, idx_next), dim=1) # (B, T+1)
        return idx

class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size,block_size)))
        #tril: same computation environment as other parameters, as it's needed in forward();
        #however, according to design language, we also want tril to be 'not an actual parameter'. 
        self.dropout = nn.Dropout(dropout)
        #dropout randomly sets off some neurons to avoid overfitting. At inference stage, we recover all neurons.
        #added when scaling up the model. 

    def forward(self, x):       #B: batch size, T: time steps (block size), C: embedding dimension
        B,T,C = x.shape
        k = self.key(x)   # (B, T, C)
        q = self.query(x) # (B, T, C)
        #compute attention scores ("affinities")
        wei =  q @ k.transpose(-2, -1) * (C**-0.5) # (B, T, C) @ (B, C, T) ---> (B, T, T)
        #perform masking to ensure that attention is only applied to previous tokens (including the current token)
        #a.k.a. decoder mode
        wei = wei.masked_fill(self.tril[:T,:T]==0, float('-inf'))
        wei = F.softmax(wei, dim=-1) 
        wei = self.dropout(wei)  # (B, T, T)
        #perform the weighted aggregation of the values
        v= self.value(x) # (B, T, C)
        out = wei @ v # (B, T, T) @ (B, T, C) ---> (B, T, C)
        return out

class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])   #generate a list of heads in parallel.
        self.proj = nn.Linear(n_embd, n_embd)
        #Projection layer that allows the concatenated attention subspace information to get 
        #integrated and properly returned to the main residual stream.
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.dropout(self.proj(out))  
        #pass on the concatenation, use dim=-1 because we are concatenating along the embedding dimension (C).
        
class FeedForward(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4*n_embd),
            nn.ReLU(),
            nn.Linear(4*n_embd, n_embd), 
            #Projection layer that allows the non-linear subspace information to get 
            #integrated and properly returned to the main residual stream.
            nn.Dropout(dropout),
        )
    
    def forward(self, x):
        return self.net(x)
    
class Block(nn.Module):
    def __init__(self, n_embd, num_heads):
        super().__init__()
        head_size = n_embd // num_heads
        self.sa_head = MultiHeadAttention(num_heads, head_size)
        self.ffwd = FeedForward(n_embd)
        self.ln1=nn.LayerNorm(n_embd)
        self.ln2=nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa_head(self.ln1(x))   #doing layernorm before computation
        x = x + self.ffwd(self.ln2(x))
        return x
    

#Unlike batchnorm, layernorm does not involve coupling between different data; It's parallel for every single token.
#It ensures no specific feature spikes out and cause gradient problems in single data.

class LayerNorm(nn.Module):  #Modern convention, different from the original paper, prefers LayerNorm to be ahead
                            # of the attention part.
    def __init__(self, dim, eps=1e-5):
        self.eps = eps
      # parameters (trained with backprop)
        self.gamma = torch.ones(dim)
        self.beta = torch.zeros(dim)
  
    def __call__(self, x):
      # calculate the forward pass
        xmean = x.mean(1, keepdim=True) # layer mean (mean across different dimensions of a single token vector)
        xvar = x.var(1, keepdim=True) # layer variance
        xhat = (x - xmean) / torch.sqrt(xvar + self.eps) # normalize to unit variance
    
        self.out = self.gamma * xhat + self.beta   
        return self.out
    
model = BigramLanguageModel()
m = model.to(device)

# create a PyTorch optimizer
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

#training:
for iter in range(max_iters):

    # every once in a while evaluate the loss on train and val sets
    if iter % eval_interval == 0:
        losses = estimate_loss()
        print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

    # sample a batch of data
    xb, yb = get_batch('train')

    # evaluate the loss
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

# generate from the model
context = torch.zeros((1, 1), dtype=torch.long, device=device)
print(decode(m.generate(context, max_new_tokens=500)[0].tolist()))

