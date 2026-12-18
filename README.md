# Convolutional Transformer for 3D Marine Fields

**Simulating Mediterranean Sea biogeochemistry with a 3D hierarchical-attention Vision Transformer in PyTorch.**

This repository contains the code and results for my MSc thesis, *Dynamic Modeling of 3-Dimensional Marine Fields: Unleashing the Power of Convolutional Transformers for Advanced Environmental Analysis* (NOVA IMS, 2023).

<!-- TODO: add one target-vs-output image here, e.g. phosphate at 60 m -->
<!-- ![Phosphate: target vs. model output](results/phosphate_target_vs_output.png) -->

---

## Highlights

- **3D Vision Transformer:** extends HAT-Net's Hierarchical Multi-Head Self-Attention (H-MHSA) from 2D images to 3D volumes (latitude × longitude × depth).
- **Regression, not classification:** the original image-classification head is replaced with a convolutional encoder–decoder that outputs a full 3D field.
- **Hybrid architecture:** convolutional layers capture local spatial structure, while hierarchical attention combines local (grid-level) and global relationships at lower cost than standard self-attention.
- **Low error:** test MSE between **0.0026 and 0.047** across five variables. Phosphate performs best, at **0.0026**.
- **Model size:** about **30M parameters** for the 30×30×30 model, trained on a single NVIDIA Quadro GV100 GPU.

---

## The problem

Deterministic ocean models such as MedBFM cover the whole 3D sea but are expensive to run. Direct observations from floats and satellites are accurate but sparse. This project tests whether a deep learning model can learn the relationships between marine variables and reproduce the deterministic model's output much faster.

Ocean variables are treated like the channels of an image. Instead of red, green and blue, each "pixel" (a 3D grid cell) holds physical variables. The model learns to predict a biogeochemical variable from them.

| | Variables |
|---|---|
| **Inputs** (3 channels) | Temperature, Salinity, Oxygen |
| **Outputs** (one model per variable) | Chlorophyll-a (CHLA), Net Primary Production (NPP), Phosphate (N1P), Nitrate (N3N), Medium Particulate Carbon (R6C) |

---

## Model architecture

The model builds on **HAT-Net** ([Liu et al., 2022](https://arxiv.org/abs/2106.03180)), adapted to 3D data and regression:

1. **Convolutional stem:** two 3D convolutions increase the channels from 3 to 64.
2. **Transformer stages:** blocks of 3D H-MHSA plus an MBConv-style MLP (depthwise-separable 3D convolutions, SiLU activation), with 3D convolutional downsampling between stages.
3. **Decoder:** 3D transposed convolutions upsample back to the original grid and produce a single output channel.

**H-MHSA in 3D:** the volume is split into small 3D grids. Local attention is computed inside each grid, then the feature map is average-pooled so global attention can be computed efficiently across the whole volume. The local and global results are combined with a residual connection.

| Version | Input size | Parameters | File | Used in thesis |
|---|---|---|---|---|
| Small region | 30 × 30 × 30 | ~30M | `code/hmhsa_v2.py` | ✅ |
| Full western Mediterranean | 31 × 65 × 75 | ~50M | `code/hmhsa_v1.py` | Proposed (needs more compute) |

---

## Data

The data comes from **MedBFM**, the Mediterranean Sea biogeochemistry model run by OGS (Italy) for the [Copernicus Marine Service](https://marine.copernicus.eu/). **The dataset isn't included in this repository.**

| Setting | Value |
|---|---|
| Period | 2015, weekly (52 samples) |
| Region | Latitude 36°–39°, longitude 2°–5° (between North Africa and the Balearic Islands) |
| Depth | 0–590 m |
| Resolution | 12 km horizontal, 20 m vertical |
| Train / validation split | 80% / 20% (random) |

<!-- TODO: describe the expected file format/folder layout that dataset.py (SEADataset) reads -->

---

## Getting started

```bash
git clone https://github.com/inesfrodrigues/Convolutional-Transformer.git
cd Convolutional-Transformer/code
pip install -r requirements.txt   # TODO: add requirements.txt (torch, timm, numpy, matplotlib)
```

Train a model (thesis settings):

```bash
python main.py \
  --data-path /path/to/medbfm/tensors \
  --epochs 2000 \
  --batch-size 5 \
  --output_dir ./output
```

> **Note:** `main.py` rescales the learning rate by `batch_size / 512`. The thesis reports an effective starting learning rate of 1e-6. Check `--lr` before you try to reproduce the results.

### Repository structure

```
code/
├── main.py        # training & evaluation entry point
├── hmhsa_v2.py    # 3D HAT-Net for 30×30×30 input (used in thesis)
├── hmhsa_v1.py    # 3D HAT-Net for 31×65×75 input
├── dataset.py     # SEADataset loader
├── engine.py      # train / evaluate loops
├── samplers.py
└── utils.py
results/           # figures and outputs
docs/              # thesis PDF
```

---

## Training setup

| Hyperparameter | Value |
|---|---|
| Epochs | 2000 |
| Optimizer | AdamW |
| Learning rate | 1e-6 |
| Batch size | 5 |
| Dropout | 0.1 |
| Loss | Mean Squared Error |
| Hardware | 1 × NVIDIA Quadro GV100, 512 GB RAM |
| Training time | ~25 hours per variable |

---

## Results

MSE after 2000 epochs:

| Variable | Train MSE | Test MSE |
|---|---|---|
| Chlorophyll-a (CHLA) | 0.0120 | 0.0407 |
| Net Primary Production (NPP) | 0.0358 | 0.0468 |
| **Phosphate (N1P)** | **0.0022** | **0.0026** |
| Nitrate (N3N) | 0.0026 | 0.0035 |
| Medium Particulate Carbon (R6C) | 0.0186 | 0.0451 |

**Key findings**
- **Phosphate and nitrate** are simulated accurately at all depths.
- **Chlorophyll-a, NPP and particulate carbon** are strong near the surface. Relative error increases at depth because the true values approach zero.
- Errors don't increase along land–sea borders.
- For CHLA, NPP and R6C, train and test loss diverge late in training. **Early stopping** would reduce overfitting and compute time.

Full colour maps, error maps and loss curves are in the [thesis](docs/) and the `results/` folder.

---

## Limitations and future work

- Trained on one year (2015) and one sub-region because of GPU memory limits.
- **Next steps:** cover the full western Mediterranean, either by tiling smaller regions or with the 31×65×75 model. Add early stopping, and train one multi-output model instead of one model per variable.

---

## Citation

```bibtex
@mastersthesis{rodrigues2023marine,
  author = {Ferreira Rodrigues, In{\^e}s},
  title  = {Dynamic Modeling of 3-Dimensional Marine Fields: Unleashing the Power of Convolutional Transformers for Advanced Environmental Analysis},
  school = {NOVA Information Management School, Universidade Nova de Lisboa},
  year   = {2023}
}
```

## Acknowledgements

- Supervised by **Mauro Castelli**, co-supervised by **Gloria Pietropolli** and **Luca Manzoni**.
- Architecture based on **HAT-Net**: Liu, Y. et al. (2022). *Vision Transformers with Hierarchical Attention.*
- Training script structure adapted from [timm](https://github.com/huggingface/pytorch-image-models) / DeiT.
- Data: MedBFM, OGS, via the Copernicus Marine Service.

## License

<!-- TODO: add a LICENSE file (e.g. MIT) and check compatibility with HAT-Net/timm licences -->
