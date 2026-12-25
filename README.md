# makemore

<div align="center">

**A tiny character-level language model that learns to create name-like words.**

![Jupyter Notebook](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white)
![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)

</div>

## Why this exists

[ Learning from Karpathy's awesome tutorial ] 

`makemore` is a hands-on notebook for understanding the simplest useful language model: a **bigram model**.

It learns which characters tend to follow one another, stores those patterns in a probability table, and uses weighted sampling to generate new names.

## How it works

```text
Training names
      │
      ▼
Character pairs  ──>  27 × 27 bigram table
(e.g. e -> m)             │
                           │ normalize rows
                           ▼
                    Probability matrix
                           │
                           ▼
               Repeated multinomial sampling
                           │
                           ▼
                  Newly generated names
```

For every character transition, the model:

1. Builds the set of characters used in the training data.
2. Counts every pair of adjacent characters.
3. Represents those counts in a 27 × 27 PyTorch tensor.
4. Normalizes each row into probabilities.
5. Samples one character at a time until it reaches the end marker.

## Inside the notebook

The notebook walks through the whole idea from first principles:

- Loading and inspecting name data
- Counting adjacent character pairs
- Creating character-to-index mappings
- Building a bigram count matrix
- Visualizing learned transitions
- Converting counts into probabilities
- Sampling with `torch.multinomial`
- Generating complete names
- Using `torch.Generator` for reproducible experiments

## Quick start

### 1. Clone the repository

```bash
git clone https://github.com/the-megg/makemore.git
cd makemore
```

### 2. Prepare a dataset

The notebook currently expects `names.txt` in the **parent directory**:

```text
.
├── makemore/
│   └── build_makemore_lessgo.ipynb
└── names.txt
```

You can download the standard `names.txt` dataset used by Andrej Karpathy's makemore course:

```bash
curl -L https://raw.githubusercontent.com/karpathy/makemore/master/names.txt -o ../names.txt
```

### 3. Install the dependencies

```bash
python -m pip install torch matplotlib jupyter
```

### 4. Launch the notebook

```bash
jupyter notebook build_makemore_lessgo.ipynb
```

Run the cells in order to train the model and generate names.

## Example

Generated words look name-like, but some may be imperfect or unexpected—that's part of the experiment.

```text
iane
kar
...
```

The notebook uses a 2147483649 seed in the final generation loop, so it is a small but reproducible experiment.

## Project structure

```text
makemore/
├── assets/
│   └── minions_salut.jpg
├── build_makemore_lessgo.ipynb
└── .vscode/
    └── settings.json
```

## Learning outcome

This project demonstrates why the model works and where its limits come from:

- Counts make the model's behavior visible.
- Probabilities make generation controllable.
- Sampling creates variety instead of always choosing the highest-probability character.
- A bigram can capture local character structure, but cannot remember long-range context.

The next step in the journey is model evaluation and moving beyond simple bigrams.

<p align="center">
  <img src="./assets/minions_salut.jpg" alt="Minion salute" width="280">
</p>

<div align="center">

**Learning language models, one character at a time.**

</div>
