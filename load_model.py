import torch
from andrej_lecture.bigram import BigramLanguageModel 
import pickle

device = 'cuda' if torch.cuda.is_available() else 'cpu'


# Recreate the exact same architecture

with open('models/bigram_vocab.pkl', 'rb') as f:
    chars = pickle.load(f)

vocab_size = len(chars)
stoi = { ch:i for i,ch in enumerate(chars) }
itos = { i:ch for i,ch in enumerate(chars) }
encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join([itos[i] for i in l])

model = BigramLanguageModel(vocab_size)
model.load_state_dict(torch.load('models/bigram1.pth', map_location=device))
model.to(device)
model.eval()  

context = torch.zeros((1, 1), dtype=torch.long, device=device)
print(decode(model.generate(context, max_new_tokens=500)[0].tolist()))