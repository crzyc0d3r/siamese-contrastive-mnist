# siamese-contrastive-mnist

A Siamese network trained with **contrastive loss** on pairs of handwritten
digits: two images go through *one shared* embedding network, and the loss
pulls same-class embeddings together while pushing different-class embeddings
at least a *margin* apart. The result is an embedding space where distance
means "how likely are these two images to show the same digit" - the basic
mechanism behind face verification, signature matching, and (with two
different encoders) CLIP-style image/text retrieval.

Two implementations of the same idea live side by side:

| Package | Framework | Data | Purpose |
| --- | --- | --- | --- |
| `siamese/` | [PyTorch](https://github.com/pytorch/pytorch) + torchvision | MNIST 28x28 (or sklearn 8x8 digits with `--fallback-digits`) | the "real" CNN version |
| `siamese_numpy/` | NumPy only, manual backprop | scikit-learn's bundled 8x8 digits (no download) | runs anywhere in seconds; every gradient is written out by hand |

The NumPy version trains in about 2 seconds on a laptop CPU and reaches
~97% pair accuracy; the sample output below comes from it.

**Status of the PyTorch path in this repository:** the code was syntax-checked
(`python -m py_compile`) and its tests are written, but it was *not executed*
where this project was assembled because PyTorch could not be installed there
(the wheel plus CUDA dependencies exceed the available disk). The tests in
`tests/test_torch.py` skip themselves automatically when `torch` is missing
and run when it is present.

## Contrastive learning in one paragraph

Supervised classification learns *what* an image is. Contrastive learning
learns *whether two things are the same*, which generalises to classes never
seen in training (a verification system does not need to retrain when a new
person enrols). Given a pair of inputs and their embeddings `z_a`, `z_b` with
Euclidean distance `D`, the contrastive loss of
[Hadsell, Chopra & LeCun (2006)](https://ieeexplore.ieee.org/document/1640964) is

```
L = (1 - y) * D^2  +  y * max(margin - D, 0)^2
```

### The pair-label convention

**`y = 0` means the pair shows the same class; `y = 1` means different.**
With that convention the first term is active for same-class pairs and pulls
them together (`D^2`); the second term is active for different-class pairs and
pushes them apart. It is easy to get this backwards - if you swap the labels,
the network happily learns to *merge* different classes. Both
`SiameseDataset` (PyTorch) and `PairSampler` (NumPy) flip a coin per anchor:
`flag == 1` means "find a same-class partner" (label 0), `flag == 0` means
"find a different-class partner" (label 1). The partner is drawn at random
until the condition holds.

### The margin

Different-class pairs stop contributing once they are `margin` apart, so the
network does not spend capacity separating pairs that are already separated;
same-class pairs are always pulled together. Without the margin the "push"
term would be unbounded and the embeddings would drift apart forever. The
margin also sets the scale of the space: with `margin = 1`, a distance
threshold of roughly 0.5-0.8 decides "same or different" (the evaluation
scripts tune the threshold on training pairs and report test accuracy).

### Connection to CLIP-style retrieval

[CLIP](https://github.com/openai/CLIP) is the same idea with two changes:
the two branches are *different* encoders (an image tower and a text tower)
instead of one shared network, and the loss is a softmax over a batch of
candidates (InfoNCE) instead of a per-pair hinge. Positives (an image and its
caption) are pulled together, everything else in the batch is pushed apart.
Once trained, retrieval is a nearest-neighbour search in the shared space -
exactly what the `evaluate` scripts here do with a distance threshold and
1-NN accuracy.

## Code map

```
siamese-contrastive-mnist/
├── siamese/                      # PyTorch implementation (syntax-checked here, see status above)
│   ├── data.py                   # MNIST via torchvision; --fallback-digits -> sklearn 8x8 digits; subsets
│   ├── dataset.py                # SiameseDataset: coin flip -> same/different partner, label 0/1
│   ├── model.py                  # EmbeddingNet (small CNN, adaptive pooling) + SiameseNetwork.forward(a, b)
│   ├── loss.py                   # ContrastiveLoss(margin): (1-y)D^2 + y clamp(margin-D, 0)^2
│   ├── train.py                  # argparse: epochs, batch, lr, margin, subset, device, embedding dim; saves .pt
│   └── evaluate.py               # pair distances, threshold accuracy, 4 example pairs, scatter PNG
├── siamese_numpy/                # pure NumPy implementation (run and verified)
│   ├── data.py                   # sklearn digits split + PairSampler (same coin-flip logic)
│   ├── model.py                  # EmbeddingMLP with manual forward/backward, He init, Adam
│   ├── loss.py                   # contrastive loss + analytic gradient dL/dz_a, dL/dz_b
│   ├── train.py                  # argparse training loop; saves .npz weights
│   └── evaluate.py               # same/different distances, tuned threshold accuracy, AUC, 1-NN, scatter
├── tests/
│   ├── test_numpy_pairs.py       # pair labels match class relationship, balance, partner != anchor
│   ├── test_numpy_loss.py        # zero-loss cases, loss gradient vs finite differences, backprop check
│   ├── test_numpy_training.py    # loss decreases, same < different distance, save/load, CLI round trip
│   └── test_torch.py             # PyTorch dataset/loss/model/training (skipped if torch is absent)
├── docs/embeddings_2d.png        # 2-D embedding of the test digits from the NumPy run below
├── requirements.txt
├── .gitignore
└── README.md
```

How the pieces fit: a *data* module produces labelled images, a *pair
sampler/dataset* turns them into `(img_a, img_b, y)` triples, the *model*
embeds both images with shared weights, the *loss* turns the two embeddings
and `y` into a scalar, and *train* loops over that. *evaluate* reuses the
model and the pair sampler on the test split.

```mermaid
flowchart LR
    D[("digit images<br/>MNIST or sklearn 8x8")] --> P["pair sampler<br/>coin flip: same or different"]
    P -->|img_a| N[shared embedding net]
    P -->|img_b| N
    N -->|z_a| L["contrastive loss<br/>y=0 pull, y=1 push to margin"]
    N -->|z_b| L
    P -->|y| L
    L -->|gradients| N
    N --> E["evaluate: distance threshold,<br/>pair accuracy, 1-NN, scatter"]
```

## Run it

```bash
pip install -r requirements.txt

# NumPy path (offline, ~3 s)
python -m siamese_numpy.train --steps 1500 --embedding-dim 16 --out artifacts/siamese_numpy.npz
python -m siamese_numpy.evaluate --weights artifacts/siamese_numpy.npz --plot artifacts/embeddings.png

# 2-D embedding for a directly plottable space
python -m siamese_numpy.train --steps 2000 --embedding-dim 2 --out artifacts/siamese_numpy_2d.npz
python -m siamese_numpy.evaluate --weights artifacts/siamese_numpy_2d.npz --plot docs/embeddings_2d.png

# PyTorch path (needs torch + torchvision)
python -m siamese.train --epochs 2 --fallback-digits --out artifacts/siamese_torch.pt      # sklearn digits, no download
python -m siamese.train --epochs 5 --subset 10000 --device auto --out artifacts/siamese_mnist.pt  # MNIST
python -m siamese.evaluate --weights artifacts/siamese_torch.pt --fallback-digits --plot artifacts/torch_embeddings.png

python -m pytest   # 16 NumPy tests (+4 PyTorch tests when torch is installed)
```

Useful flags: `--margin` (default 1.0), `--lr`, `--batch-size`, `--subset N`
(PyTorch: train on N random images), `--device cpu|cuda|mps|auto`,
`--threshold` (evaluate at a fixed distance instead of tuning it on training
pairs).

## Sample output

`python -m siamese_numpy.train --steps 1500 --embedding-dim 16` followed by
`python -m siamese_numpy.evaluate` (actual run, CPU):

```
digits: 1437 train / 360 test images, 64 features
step     1  loss 0.5418  (0.0s)
step   100  loss 0.1438  (0.1s)
step   500  loss 0.0328  (0.6s)
step  1000  loss 0.0129  (1.2s)
step  1500  loss 0.0063  (1.8s)
loss: first 100 steps 0.1438 -> last 100 steps 0.0063
saved weights to artifacts/siamese_numpy.npz

test pairs: 1000 (balanced same/different), embedding_dim=16
mean distance  same-class: 0.246   different-class: 1.181
pair accuracy at distance threshold 0.761: 96.8%   AUC: 0.996
1-NN classification accuracy in embedding space: 98.6%

example pairs (same / different alternating):
pair 1: digit 2 vs digit 2  distance=0.107  similarity=0.903  truth=same      predicted=same      [correct]
pair 2: digit 8 vs digit 4  distance=0.993  similarity=0.502  truth=different predicted=different [correct]
pair 3: digit 3 vs digit 3  distance=0.339  similarity=0.747  truth=same      predicted=same      [correct]
pair 4: digit 0 vs digit 3  distance=1.478  similarity=0.404  truth=different predicted=different [correct]
```

The 2-D run (`--embedding-dim 2`, 2000 steps, 2.4 s) reaches 94.7% pair
accuracy / AUC 0.990 and produces this embedding of the 360 test digits:

![2-D Siamese embedding of the test digits](docs/embeddings_2d.png)

Same-class pairs sit at distance ~0.3, different-class pairs at ~1.7 -
comfortably beyond the margin of 1.0.

## Implementation notes

* **Shared weights, one batch.** Because both branches use the same
  parameters, the NumPy trainer stacks `img_a` and `img_b` into one batch,
  runs a single forward pass, splits the output, and backpropagates the
  stacked `[dL/dz_a; dL/dz_b]`. The gradients of the two branches add up
  automatically - no need to run the network twice.
* **Gradient of the loss.** With `diff = z_a - z_b`: same pairs give
  `dL/dz_a = 2 * diff`; different pairs inside the margin give
  `dL/dz_a = -2 * (margin - D) * diff / D`, and zero beyond it. The tests
  check both this formula and the full backprop against finite differences.
* **Honest threshold.** The "same or different" distance threshold is tuned
  on *training* pairs and then applied to test pairs, so the reported
  accuracy is not optimistically fitted to the test set.
* **PyTorch model.** Two conv layers with adaptive average pooling to 4x4,
  so the same network accepts 28x28 MNIST and 8x8 sklearn digits. If MNIST
  cannot be downloaded, `siamese.data.load_split` falls back to the sklearn
  digits automatically.

## References

* Hadsell, Chopra, LeCun. *Dimensionality Reduction by Learning an Invariant
  Mapping*, CVPR 2006 - the contrastive loss.
* Koch, Zemel, Salakhutdinov. *Siamese Neural Networks for One-shot Image
  Recognition*, ICML-W 2015.
* Radford et al. *Learning Transferable Visual Models From Natural Language
  Supervision* (CLIP), 2021 - contrastive image/text retrieval.
* [PyTorch](https://github.com/pytorch/pytorch), [torchvision](https://github.com/pytorch/vision),
  [scikit-learn digits dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html).
