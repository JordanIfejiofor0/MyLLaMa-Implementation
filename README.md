# MyLLaMa-Implementation
# LLaMA-Style Language Model From Scratch

A decoder-only Transformer built from scratch in PyTorch, based on the architecture introduced by **LLaMA**.

This project was the next stage of my language-model work after building a GPT-2 style Transformer. Rather than simply changing the code, I spent several weeks studying modern LLM architecture and understanding why newer models moved away from the original GPT-2 design.

The project focuses on implementing the major architectural ideas behind LLaMA, preparing a large-scale tokenized dataset, and understanding how the different components fit together to create a modern language model.

---

## The Journey From GPT-2 → LLaMA

This project started with my previous GPT-2 implementation.

I already understood the basic Transformer architecture, but I wanted to understand how models such as LLaMA improved and modernized that architecture.

Instead of jumping straight into implementation, I spent weeks breaking down the architecture and learning the reasoning behind each component.

The progression was roughly:

```text
GPT-2
  │
  ├── Learned how decoder-only Transformers work
  ├── Multi-head self-attention
  ├── LayerNorm
  ├── MLP / Feed-Forward Network
  ├── Positional Embeddings
  │
  ↓
Study Modern LLM Architecture
  │
  ├── RMSNorm
  ├── RoPE
  ├── SwiGLU
  ├── Pre-Normalization
  ├── Grouped Query Attention
  ├── KV Cache
  └── Modern training / data pipelines
  │
  ↓
LLaMA-Style Transformer
```

The goal wasn't just to reproduce an architecture.

The goal was to understand **why these changes exist and what problems they solve.**

---

# Architecture

The model is a decoder-only Transformer following the main design principles of LLaMA.

The architecture includes:

* RMSNorm
* Rotary Positional Embeddings (RoPE)
* Causal self-attention
* Pre-normalization
* SwiGLU feed-forward networks
* Residual connections
* Transformer blocks
* Weight tying
* Modernized vocabulary configuration

The core structure is:

```text
Input Tokens
     │
     ▼
Token Embeddings
     │
     ▼
┌──────────────────────────┐
│      Transformer Block   │
│                          │
│       RMSNorm            │
│          ↓               │
│   Causal Self-Attention  │
│       + RoPE             │
│          ↓               │
│   Residual Connection    │
│          ↓               │
│       RMSNorm            │
│          ↓               │
│       SwiGLU MLP         │
│          ↓               │
│   Residual Connection    │
└──────────────────────────┘
             │
             × 12
             │
             ▼
         RMSNorm
             │
             ▼
      Language Model Head
             │
             ▼
           Logits
```

---

# RMSNorm

One of the first major changes from my GPT-2 implementation was replacing LayerNorm with **RMSNorm**.

Instead of centering the activations using their mean, RMSNorm normalizes based on the root mean square of the activations.

Conceptually:

```text
GPT-2:
LayerNorm

LLaMA:
RMSNorm
```

Learning why LLaMA uses RMSNorm helped me understand normalization as more than just a layer that gets added to a Transformer.

---

# Rotary Positional Embeddings

I also implemented **RoPE (Rotary Positional Embeddings)**.

My previous GPT-2 implementation relied on learned positional embeddings.

RoPE takes a different approach by encoding positional information through rotations applied to the query and key representations.

```text
GPT-2

Token Embedding
      +
Position Embedding
      ↓
Transformer


LLaMA

Token Embedding
      ↓
Attention
      ↓
RoPE applied to Q/K
```

Learning RoPE was one of the major parts of the transition because it required understanding how positional information can be represented directly inside the attention mechanism.

---

# SwiGLU

The traditional GPT-2 MLP was replaced with a **SwiGLU** feed-forward network.

Instead of a simple:

```text
Linear
  ↓
GELU
  ↓
Linear
```

the LLaMA-style implementation uses a gated structure:

```text
Input
 │
 ├───────────────┐
 │               │
 ▼               ▼
Linear          Linear
 │               │
 ▼               ▼
SiLU            Gate
 │               │
 └───────×───────┘
         │
         ▼
       Linear
```

Understanding this component helped me see how modern Transformer feed-forward networks differ from the original GPT architecture.

---

# Attention

The model uses causal self-attention so that tokens cannot attend to future tokens.

For each position, the model computes:

```text
Q = Query
K = Key
V = Value
```

and calculates attention using:

```text
Attention(Q, K, V)
```

with a causal mask preventing information from future tokens from leaking into the current prediction.

I also studied **Grouped Query Attention (GQA)** and **KV caching** as part of understanding modern attention implementations and efficient inference.

These concepts were important because modern LLM architecture isn't only about making the model larger — inference efficiency and memory usage become increasingly important as context length and model size grow.

---

# Model Configuration

The current configuration is:

```python
@dataclass
class ModelConfig:
    block_size: int = 2048
    n_embd: int = 768
    n_head: int = 12
    n_layer: int = 12
    multiple_of: int = 256
    vocab_size: int = 50304
    device: str = "cuda"
```

| Parameter           |  Value |
| ------------------- | -----: |
| Context Length      |   2048 |
| Embedding Dimension |    768 |
| Attention Heads     |     12 |
| Transformer Layers  |     12 |
| MLP Multiple        |    256 |
| Vocabulary Size     | 50,304 |
| Device              |   CUDA |

The `multiple_of` parameter is used when determining the hidden dimension of the SwiGLU feed-forward network.

---

# Data Preparation

A major part of this project wasn't just writing the Transformer.

I also learned how to prepare data for training at a much larger scale.

Instead of repeatedly loading and tokenizing text during training, the dataset is tokenized beforehand and stored as a binary file.

The preprocessing pipeline is:

```text
Raw Text
   │
   ▼
GPT-2 Tokenizer
   │
   ▼
Token IDs
   │
   ▼
uint16 NumPy Array
   │
   ▼
train.bin
```

I prepared the dataset in chunks rather than loading the entire dataset into memory at once.

The preprocessing script targets **5 billion tokens**:

```python
target_tokens = 5_000_000_000
```

The text is read in chunks, tokenized, converted into `uint16`, and written directly to the binary dataset.

This allows the dataset to be processed without requiring the entire text corpus to exist in memory simultaneously.

### Simplified Pipeline

```python
with open("random.txt", "r", encoding="utf-8") as f:
    while total < target_tokens:

        chunk = f.read(chunk_size)

        ids = enc.encode(chunk)

        ids = np.array(ids, dtype=np.uint16)

        ids.tofile(out)
```

The resulting `train.bin` contains the token IDs that can be efficiently loaded during training.

---

# Why `uint16`?

The tokenizer vocabulary contains only around 50k possible token IDs:

```text
50,304 tokens
```

Since this is well below the maximum value representable by an unsigned 16-bit integer, the token IDs can be stored using:

```text
uint16
```

instead of a larger integer type.

This significantly reduces the amount of storage required for a multi-billion-token dataset.

For a project working with billions of tokens, seemingly small decisions like this become important.

---

# Training Data Scale

The preprocessing pipeline is designed around:

```text
5,000,000,000 tokens
```

That was an important step in my understanding of LLM training.

Previously, my language-model projects focused more heavily on the architecture itself.

This project pushed me to think about the entire pipeline:

```text
Data
 ↓
Tokenization
 ↓
Binary Dataset
 ↓
Batching
 ↓
Transformer
 ↓
Loss
 ↓
Backpropagation
 ↓
Optimizer
 ↓
Model Checkpoints
```

The model is only one part of training a language model.

---

# What I Learned

This project represents a much deeper understanding of Transformers compared to my earlier GPT-2 implementation.

### Transformer Architecture

I learned how the major components of a modern decoder-only Transformer fit together and, more importantly, **why they are designed that way**.

### RMSNorm

Understanding why modern architectures use RMSNorm instead of the original LayerNorm design.

### RoPE

Learning how positional information can be incorporated directly into attention through rotations.

### SwiGLU

Understanding gated feed-forward networks and why modern LLMs use them instead of the original GPT-2 MLP.

### Attention Efficiency

Studying techniques such as Grouped Query Attention and KV caching helped me understand the computational and memory bottlenecks that appear during LLM inference.

### Data Engineering

I learned that training an LLM isn't just about implementing a Transformer.

Preparing billions of tokens requires thinking about:

* Tokenization
* Memory usage
* Binary storage
* Data types
* Streaming/chunked processing
* Efficient dataset loading

---

# GPT-2 vs LLaMA

One of the main purposes of this project was understanding the evolution between the two architectures.

| Component               | GPT-2                   | LLaMA-style                       |
| ----------------------- | ----------------------- | --------------------------------- |
| Normalization           | LayerNorm               | RMSNorm                           |
| Position Information    | Learned embeddings      | RoPE                              |
| MLP                     | GELU                    | SwiGLU                            |
| Normalization Placement | Post-Norm               | Pre-Norm                          |
| Context                 | 1024                    | 2048                              |
| Vocabulary              | 50,257                  | 50,304                            |
| Attention               | Multi-Head              | Modern attention concepts studied |
| Dataset Pipeline        | Tokenized training data | Large binary token dataset        |

The important part of this comparison isn't simply that one architecture has different components.

It shows how Transformer architectures evolved as researchers pushed toward **larger, more efficient, and more stable language models.**

---

# Technologies

* Python
* PyTorch
* NumPy
* tiktoken
* CUDA
* Transformer architecture
* LLaMA architecture

---

# Project Goal

The ultimate goal of this project was to move beyond simply *using* Transformer architectures and start understanding how modern LLMs are actually built.

I went from implementing a GPT-2 style Transformer to spending weeks studying the architecture behind LLaMA and then implementing the major components myself.

The project gave me a much stronger foundation for understanding modern language models and future work involving Transformers, LLMs, and robotics.

---

## Future Work

Possible next steps include:

* Training the model on the prepared multi-billion-token dataset
* Improving the training pipeline
* Implementing efficient KV caching
* Experimenting with Grouped Query Attention
* Optimizing inference
* Experimenting with larger datasets and models
* Comparing GPT-2 and LLaMA-style training behaviour

---

## Author

Built from scratch in **PyTorch** while studying modern Transformer and LLM architecture.

This project represents my transition from understanding the basic GPT architecture to studying and implementing the design principles used in modern LLMs.

