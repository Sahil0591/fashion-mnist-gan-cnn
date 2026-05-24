# Fashion MNIST CNN + GANs

This project trains a CNN classifier on Fashion MNIST and then uses it to evaluate
an unconditional GAN and a conditional GAN. The notebook contains the narrative,
figures, and results, while the source code under `src/` keeps the core logic
clean and reusable.

## Project Structure

- `fashion-mnist-cnn-gan.ipynb`: Main report and plots.
- `src/`: Models, training loops, and evaluation helpers.
- `assets/`: Optional exported figures.
- `docs/`: Assignment reference material.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run

Open the notebook and run cells top to bottom:

```bash
jupyter notebook fashion-mnist-cnn-gan.ipynb
```

## Notes

- The dataset is downloaded automatically into `data/`, which is gitignored.
- GPU is optional. If you want CUDA wheels, install PyTorch from
  https://pytorch.org/get-started/locally/.
