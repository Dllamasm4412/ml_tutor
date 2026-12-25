# TorchLab: work through the 24 notebooks in order

Start with lesson 1 and go down the list. Each entry names the earlier lessons it needs, so check those are done first. In each notebook, run the setup cell, then the worked examples, then write your own code under the exercise heading. The notebooks have no saved outputs, so run each cell yourself. Grading, tutor feedback and progress tracking are only in the full TorchLab app.

1. [Batch matrix multiplication and broadcasting](torchlab-tensor-ops.ipynb) · Core · 45 min · `torchlab-tensor-ops.ipynb`
   - Objective: Predict the output shape of a batched projection and explain which axis the matrix product contracts.
   - Needs first: nothing (start here)
2. [Autograd and backpropagation](torchlab-autograd.ipynb) · Core · 45 min · `torchlab-autograd.ipynb`
   - Objective: Compute a first-order vector–Jacobian product for a batched projection and verify a component using finite differences.
   - Needs first: Batch matrix multiplication and broadcasting
3. [Neural network from scratch](torchlab-scratch-network.ipynb) · Core · 55 min · `torchlab-scratch-network.ipynb`
   - Objective: Compute a two-layer classifier’s stable mean cross-entropy and all four parameter gradients by hand in PyTorch, then verify them against autograd.
   - Needs first: Autograd and backpropagation
4. [Leakage-aware evaluation](torchlab-leakage-metrics.ipynb) · Supplementary · 35 min · `torchlab-leakage-metrics.ipynb`
   - Objective: Build a subject-separated split, compute macro recall over supported validation classes, and explain what the resulting estimate can support.
   - Needs first: nothing (start here)
5. [Reproducible training pipelines](torchlab-training-pipeline.ipynb) · Core · 50 min · `torchlab-training-pipeline.ipynb`
   - Objective: Train and evaluate a subject-separated classifier and reproduce an uninterrupted CPU run from an epoch-boundary checkpoint.
   - Needs first: Neural network from scratch, Leakage-aware evaluation
6. [Convolutional neural networks](torchlab-cnn.ipynb) · Core · 45 min · `torchlab-cnn.ipynb`
   - Objective: Build a two-layer 1D morphology classifier and audit its output lengths, channel mixing, and receptive field.
   - Needs first: Reproducible training pipelines
7. [RNN, LSTM, and GRU](torchlab-recurrent.ipynb) · Core · 40 min · `torchlab-recurrent.ipynb`
   - Objective: Implement a batched recurrent update that preserves the last valid state and emits zeros for padded steps.
   - Needs first: Reproducible training pipelines
8. [Denoising autoencoders](torchlab-autoencoder.ipynb) · Core · 45 min · `torchlab-autoencoder.ipynb`
   - Objective: Implement a differentiable bottleneck reconstruction and compute mean squared error over observed targets. Compare held-out reconstruction error with a noisy-input baseline.
   - Needs first: Reproducible training pipelines
9. [Time-frequency representations and encoders](torchlab-time-frequency.ipynb) · Core · 45 min · `torchlab-time-frequency.ipynb`
   - Objective: Build a batched STFT frontend, recover timed spectral content from synthetic signals, and audit the units and shapes passed to an encoder.
   - Needs first: Batch matrix multiplication and broadcasting, Convolutional neural networks
10. [Classical baselines for held-out subjects](torchlab-classical-baselines.ipynb) · Supplementary · 40 min · `torchlab-classical-baselines.ipynb`
   - Objective: Fit a nearest-centroid baseline on training subjects and score the held-out windows using training-only feature scales.
   - Needs first: Batch matrix multiplication and broadcasting, Leakage-aware evaluation
11. [Scaled dot-product attention from scratch](torchlab-self-attention.ipynb) · Core · 50 min · `torchlab-self-attention.ipynb`
   - Objective: Implement stable scaled dot-product attention and verify context values, mask behavior, and gradients against PyTorch.
   - Needs first: Batch matrix multiplication and broadcasting, Reproducible training pipelines
12. [Multi-head attention](torchlab-multi-head.ipynb) · Core · 35 min · `torchlab-multi-head.ipynb`
   - Objective: Split projected features into attention heads, verify feature order, and merge head outputs while preserving gradient flow.
   - Needs first: Scaled dot-product attention from scratch
13. [Transformer encoder](torchlab-encoder.ipynb) · Core · 50 min · `torchlab-encoder.ipynb`
   - Objective: Implement a pre-normalized Transformer encoder block and verify its residuals, bidirectional attention, and padding behavior.
   - Needs first: Multi-head attention
14. [GPT-style Transformer decoder](torchlab-decoder.ipynb) · Core · 50 min · `torchlab-decoder.ipynb`
   - Objective: Build a causal attention decoder head, verify prefix invariance, and align its logits with shifted next-token targets.
   - Needs first: Multi-head attention, Reproducible training pipelines
15. [Time-series Transformer](torchlab-time-series-transformer.ipynb) · Core · 40 min · `torchlab-time-series-transformer.ipynb`
   - Objective: Build multichannel patch tokens with stable sample order and validity, and explain what the mask can establish about attention and leakage.
   - Needs first: Transformer encoder, Time-frequency representations and encoders
16. [Masked patch reconstruction](torchlab-masked-ae.ipynb) · Core · 45 min · `torchlab-masked-ae.ipynb`
   - Objective: Build a masked reconstruction objective that isolates hidden targets from the encoder and normalizes over hidden valid elements.
   - Needs first: Transformer encoder, Denoising autoencoders
17. [Contrastive learning](torchlab-contrastive.ipynb) · Core · 40 min · `torchlab-contrastive.ipynb`
   - Objective: Implement symmetric InfoNCE over aligned views and diagnose how temperature, pairing, and false negatives affect the objective.
   - Needs first: Reproducible training pipelines, Leakage-aware evaluation
18. [Multimodal fusion and cross-attention](torchlab-multimodal.ipynb) · Core · 50 min · `torchlab-multimodal.ipynb`
   - Objective: Implement masked cross-attention between modalities, then audit timestamp alignment, padding, and behavior when a modality is absent.
   - Needs first: Multi-head attention, Contrastive learning
19. [Transfer, fine-tuning, and LoRA](torchlab-adaptation.ipynb) · Core · 45 min · `torchlab-adaptation.ipynb`
   - Objective: Implement a frozen projection with a trainable low-rank update, audit its gradients, and compare trainable parameter counts.
   - Needs first: Transformer encoder, Reproducible training pipelines
20. [Reproducible software practice](torchlab-software-practice.ipynb) · Supplementary · 35 min · `torchlab-software-practice.ipynb`
   - Objective: Build and validate a canonical run manifest with explicit split membership, then explain clean module boundaries and Git/CI fixtures.
   - Needs first: nothing (start here)
21. [Observable ML services and canary rollout](torchlab-system-design.ipynb) · Supplementary · 35 min · `torchlab-system-design.ipynb`
   - Objective: Implement a support-aware canary health gate and distinguish serving health from model quality.
   - Needs first: Leakage-aware evaluation
22. [Error analysis and calibration](torchlab-evaluation.ipynb) · Core · 40 min · `torchlab-evaluation.ipynb`
   - Objective: Compute sample and subject-weighted accuracy and confidence-bin ECE, then audit supported error slices and data provenance.
   - Needs first: Reproducible training pipelines, Leakage-aware evaluation
23. [Bounded batch inference](torchlab-optimization.ipynb) · Core · 40 min · `torchlab-optimization.ipynb`
   - Objective: Implement graph-free bounded row inference and explain a measured throughput and temporary-memory tradeoff.
   - Needs first: Reproducible training pipelines, Error analysis and calibration
24. [Versioned inference and reversible deployment](torchlab-deployment.ipynb) · Core · 50 min · `torchlab-deployment.ipynb`
   - Objective: Implement a validated versioned inference boundary with training-consistent preprocessing and rehearse an offline canary rollback.
   - Needs first: Error analysis and calibration, Reproducible software practice, Observable ML services and canary rollout
