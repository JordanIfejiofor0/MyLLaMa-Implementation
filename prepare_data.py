import torch
import numpy as np
import tiktoken


enc = tiktoken.get_encoding("gpt2")
target_tokens = 5_000_000_000
chuck_size = 50_000_00
total = 0
with open("random.txt","r",encoding="utf-8") as f, open("train.bin", "wb") as out:
    while total < target_tokens:
        chunk = f.read(chuck_size)

        if not chunk:
            break

        ids = enc.encode(chunk)

        remaining = target_tokens - total

        #If this chunk execced 5b, trim it
        if len(ids) > remaining:
            ids = ids[:remaining]

        ids = np.array(ids,dtype=np.uint16)
        ids.tofile(out)

        total += len(ids)

        print(f"{total:,}/{target_tokens}")
