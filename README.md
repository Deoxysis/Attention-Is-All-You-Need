This project is an implementation of the famous 2017 paper **"Attention Is All You Need"** using PyTorch. It is designed for learning and demonstration.
## Attention Is All You Need (2017)

The paper **"Attention Is All You Need"** introduced the **Transformer**, a neural network architecture that replaces recurrent (RNN/LSTM) and convolutional (CNN) networks with **self-attention** mechanisms.

### Key Ideas
- **Self-attention:** Each word attends to every other word in the sequence to capture context, regardless of distance.
- **Multi-head attention:** Multiple attention heads learn different relationships in parallel.
- **Positional encoding:** Adds positional information since Transformers process all tokens simultaneously.
- **Encoder-decoder architecture:** The encoder processes the input, while the decoder generates the output.

### Impact
- Enables parallel processing, making training much faster than RNNs.
- Captures long-range dependencies more effectively.
- Forms the foundation of modern language models such as GPT and BERT.

The paper demonstrated that self-attention alone is sufficient for sequence modeling, fundamentally changing natural language processing and becoming the basis for today's large language models.

<p align="center">
  <img src="https://i.ibb.co/TXnz7S1/Screenshot-2026-07-10-123526.png"
       alt="Transformer Architecture"
       width="450">
</p>

## Features
- Scaled Dot-Product Attention
- Multi-Head Attention
- Positional Encoding
- Encoder and Decoder Blocks
- Feed Forward Networks

## Repository Structure
All components are within the model directory. Some sample data is witihn the data directory.

## Requirements
- PyTorch
- PyYAML

## Installation
pip install -r 'requirements.txt'
## Usage
python sample_train.py

## References
- <a href = 'https://arxiv.org/abs/1706.03762'>Attention Is All You Need (2017)</a>
