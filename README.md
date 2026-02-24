# MoSA

<p align="center">
  <img src="assets/mosa.png" alt="MoSA overview" width="900" />
</p>

MoSA (Mosaic Shared Adaptation) provides a parameter-sharing approach for efficiently fine-tuning large language models. This repository extends LLaMA Factory with modules and examples focused on MoSA training.

- Paper: ["MoSA: Mosaic Shared Adaptation of Large Language Models" (ICLR 2026, Poster)](https://openreview.net/forum?id=jg8JIKBAlb)
## Features

- Parameter-efficient fine-tuning through Mosaic Shared Adaptation.
- Compatible with the wide range of models supported by LLaMA Factory.
- Includes example scripts for training and evaluation with MoSA.

## Installation

Clone the repository and install the dependencies:

```bash
pip install -e .
pip install jieba
pip install nltk
pip install rouge_chinese
pip install tensorboard
pip install sacrebleu
```

## Quickstart

To launch a MoSA training run, use one of the provided example scripts:

```bash
bash examples/train_mosa/mosa.sh
```
The implementation is in `src/llamafactory/model/model_utils/mosa.py`.
The script demonstrates how to configure the equivalent rank and target modules for MoSA.

## License

This project is licensed under the [Apache-2.0 License](LICENSE).

## Citation

If you use MoSA in your work, please cite:

```bibtex
@inproceedings{
wang2026mosa,
title={Mo{SA}: Mosaic Shared Adaptation of Large Language Models},
author={Xiequn Wang and Zhan Zhuang and Shengda Luo and Yu Zhang},
booktitle={The Fourteenth International Conference on Learning Representations},
year={2026},
url={https://openreview.net/forum?id=jg8JIKBAlb}
}
```
