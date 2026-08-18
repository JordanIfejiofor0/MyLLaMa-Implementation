import torch
import tiktoken
from llama import Model
from configs import ModelConfig
import math
import time
import numpy as np

#HyperParamters
B = 8
T = 256

max_iters = 200000
max_lr = 6e-4
min_lr = max_lr * 0.1
warmup_steps = 2000
max_steps = max_iters

eval_iters = 200
gen_iters = 500
checkpoint_iters = 10000

num_samples = 3


device = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_float32_matmul_precision("high")

if device == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

class DataLoaderLite:
    def __init__(self,B,T, tokens):
        self.B = B
        self.T = T
        self.tokens = tokens
        self.current_position = 0

        print(f"Loaded {len(self.tokens)} tokens")

    def next_batch(self):
        B,T = self.B, self.T

        if self.current_position + B*T + 1 >= len(self.tokens):
            self.current_position = 0

        buf = torch.from_numpy(self.tokens[
            self.current_position:
            self.current_position + B*T + 1
        ]
        ).long()
        x = buf[:-1].view(B,T)
        y = buf[1:].view(B,T)

        self.current_position += B*T
        return x,y
#------------------------------------------------------------------

tokens = np.memmap("train.bin",dtype=np.uint16,mode="r")
print(f"Total tokens: {len(tokens)}")
#------------------------------------------------------------------

n = int(0.9 * len(tokens))
train_tokens = tokens[:n]
val_tokens = tokens[n:]



train_loader = DataLoaderLite(B,T,train_tokens)
val_loader = DataLoaderLite(B,T,val_tokens)


model = Model(ModelConfig())
model.to(device)
model = torch.compile(model)

#------------------------------------------------------------------



def get_lr(it):
    if it < warmup_steps:
        return max_lr * (it+1) / warmup_steps

    if it > max_steps:
        return min_lr

    decay_ratio = (it- warmup_steps) / (max_steps - warmup_steps)
    assert 0 <= decay_ratio <= 1
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (max_lr - min_lr)
#---------------------------------------------------------------------------------------------------------

@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()

    for split in ['train','val']:
        losses = torch.zeros(eval_iters)

        for k in range(eval_iters):
            if split == "train":
                X,Y = train_loader.next_batch()

            if split == "val":
                X,Y = val_loader.next_batch()

            X,Y = X.to(device), Y.to(device)

            with torch.autocast(device_type=device,dtype = torch.bfloat16):
                logits,loss = model(X,Y)

            losses[k] = loss.item()

        out[split] = losses.mean()

    model.train()
    return out
#---------------------------------------------------------------------------------------------------------
optimizer = torch.optim.AdamW(model.parameters(),lr=max_lr,betas=(0.9,0.95), eps=1e-8,weight_decay=1e-1)

enc = tiktoken.get_encoding("gpt2")
for step in range(max_iters):
    t0 = time.time()

    x,y = train_loader.next_batch()
    x = x.pin_memory().to(device, non_blocking=True)
    y = y.pin_memory().to(device, non_blocking=True)    
    optimizer.zero_grad(set_to_none=True)

    with torch.autocast(device_type=device,dtype=torch.bfloat16):
        logits,loss = model(x,y)

    loss.backward()

    norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)

    lr = get_lr(step)
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr


    optimizer.step()
    t1 = time.time()
    dt = (t1 - t0)*1000 #Time differnce in milliseconds
    tokens_per_sec = (train_loader.B * train_loader.T) / (t1 - t0)
    if step % eval_iters == 0 or step == max_iters -1:
        losses = estimate_loss()
        print(
            f"step: {step} | "
            f"train loss: {losses['train']:.4f} | "
            f"val loss: {losses['val']:.4f} | "
            f"lr: {lr:.4e} | "
            f"norm: {norm:.4f} | "
            f"dt : {dt:.2f} ms | "
            f"tok/sec: {tokens_per_sec:.2f}"
        )

    if step % gen_iters == 0 or step == max_iters - 1:
        print(f"------------------- Generation for step {step} -----------------------")
                # generate from the model
        
        model.eval()
        for k in range(num_samples):
            context = torch.zeros((1, 1), dtype=torch.long, device=device)
            print(enc.decode(model.generate(context, max_new_tokens=100,temperature=0.8,top_k=200,top_p=0.95)[0].tolist()))
            print('---------------------------------------------------')
        model.train()

    if step % checkpoint_iters == 0 or step == max_iters -1:
        #save_checkpoint(step,model,optimizer,loss) No checkpoint yet