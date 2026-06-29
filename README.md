# Robust Audio Watermarking with Learnable Embedding Technique and Genetic Optimization

Official implementation of the paper:

**Robust Audio Watermarking with Learnable Embedding Technique and Genetic Optimization**

Published in **Digital Signal Processing (Elsevier)**.

## Overview

This repository contains the implementation of a deep learning-based audio watermarking framework for robust and imperceptible copyright protection. The proposed method combines:

- Learnable watermark embedding
- Genetic Algorithm (GA)-based optimization
- Attack-aware training
- Robust watermark extraction under common audio distortions

## Features

- Deep learning-based audio watermarking
- High imperceptibility
- Robust watermark recovery
- Attack simulation
- Genetic Algorithm optimization
- PyTorch implementation

## Project Structure

```
├── models/
├── datasets/
├── attacks/
├── utils/
├── checkpoints/
├── train.py
├── inference.py
└── requirements.txt
```

## Installation

```bash
pip install -r requirements.txt
```

## Training

```bash
python train.py
```

## Inference

```bash
python inference.py
```

## Citation

If you use this work, please cite:

```bibtex
@article{Nayeem2026,
  title={Robust Audio Watermarking with Learnable Embedding Technique and Genetic Optimization},
  author={Jannatul Nayeem and Hak-Bum Lee and Young-Ho Seo},
  journal={Digital Signal Processing},
  year={2026},
  publisher={Elsevier}
}
```

## License

This project is released for academic and research purposes.
