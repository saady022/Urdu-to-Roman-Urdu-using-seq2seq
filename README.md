# Neural Machine Translation: Urdu to Roman Urdu

A low-resource transliteration system designed for Urdu poetic text using a Sequence-to-Sequence (Seq2Seq) neural network architecture. 

## Architecture Overview
This project implements a custom NMT model built from scratch using PyTorch:
* **Encoder:** 2-layer Bidirectional LSTM (BiLSTM)[cite: 1] to capture the dense contextual meaning of the morphologically rich Urdu input.
* **Decoder:** 4-layer LSTM[cite: 1] utilizing greedy decoding for inference and teacher forcing during the training phase.
* **Preprocessing:** Implemented custom Urdu preprocessing to normalize Nastaliq characters and utilized custom subword tokenization (BPE) to address sparse text[cite: 1].

## Evaluation Metrics
The model underwent structured hyperparameter tuning and was evaluated on the following metrics[cite: 1]:
* **BLEU Score:** To measure n-gram overlap and word-level translation accuracy[cite: 1].
* **Character Error Rate (CER):** The primary metric for transliteration, ensuring strict spelling accuracy at the character level[cite: 1].
* **Perplexity:** Monitored during training to evaluate the cross-entropy loss distribution[cite: 1].

## Repository Contents
* `train_and_eval.ipynb`: The complete training loop, custom PyTorch DataLoader, and evaluation metrics.
* `bpe_tokenizer.json`: The trained Byte-Pair Encoding subword tokenizer.
* `Urdu_Transliterator_Custom.pt`: A lightweight model checkpoint (Note: This is a demonstration checkpoint trained on a subset of the data. Full-weight convergence requires ~50 epochs on a GPU).

## How to Run Inference
```bash
pip install -r requirements.txt
