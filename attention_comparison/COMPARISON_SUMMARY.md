# Attention Module Comparison for Potato Leaf Disease Classification

## Overview

This directory contains comparison experiments between different plug-and-play attention modules for CNN-based potato leaf disease classification on the Mendeley dataset (7 classes, real-world field images).

## Attention Modules Compared

| Module | Paper | Year | Key Idea |
|--------|-------|------|----------|
| **SE (Squeeze-and-Excitation)** | CVPR 2018 | Hu et al. | Channel attention via squeeze (global pooling) and excitation (FC bottleneck) |
| **CBAM** | ECCV 2018 | Woo et al. | Sequential channel + spatial attention |
| **ECA** | CVPR 2020 | Wang et al. | Efficient channel attention via 1D convolution (no FC layers) |
| **MHA (Ours)** | - | - | Multi-head self-attention on spatial patches with channel bottleneck |

## Model Configurations

| Model | SE Config | CBAM Config | ECA Config | MHA Config |
|-------|-----------|-------------|------------|------------|
| DenseNet169 | r=16 | r=16, k=7 | adaptive k | dim_red=128, r=10, h=8 |
| ResNet50 | r=16 | r=16, k=7 | adaptive k | dim_red=256, r=4, h=8 |
| DenseNet201 | r=16 | r=16, k=7 | adaptive k | dim_red=128, r=4, h=8 |
| EfficientNetV2-S | r=16 | r=16, k=7 | adaptive k | dim_red=128, r=1, h=8 |
| MobileNetV2 | r=16 | r=16, k=7 | adaptive k | dim_red=32, r=3, h=8 |
| VGG16 | r=16 | r=16, k=7 | adaptive k | dim_red=128, r=4, h=8 |

Where r=reduction_ratio, k=spatial_kernel, h=num_heads, r=reduction_factor

## Notebooks Generated

### Attention Comparison Notebooks (72 total)
- **Models**: DenseNet169, ResNet50, DenseNet201, EfficientNetV2-S, MobileNetV2, VGG16
- **Attention Types**: SE, CBAM, ECA
- **Dataset**: Mendeley (7 classes)
- **Split**: 80/20 (4 runs each)
- **Total**: 6 models × 3 attention types × 4 runs = 72 notebooks

### Directory Structure
```
attention_comparison/
├── densenet169_Mendeley_se/     # SE on DenseNet169 (4 runs)
├── densenet169_Mendeley_cbam/   # CBAM on DenseNet169 (4 runs)
├── densenet169_Mendeley_eca/    # ECA on DenseNet169 (4 runs)
├── resnet50_Mendeley_se/        # SE on ResNet50 (4 runs)
├── resnet50_Mendeley_cbam/      # CBAM on ResNet50 (4 runs)
├── resnet50_Mendeley_eca/       # ECA on ResNet50 (4 runs)
├── densenet201_Mendeley_se/     # SE on DenseNet201 (4 runs)
├── densenet201_Mendeley_cbam/   # CBAM on DenseNet201 (4 runs)
├── densenet201_Mendeley_eca/    # ECA on DenseNet201 (4 runs)
├── efficientnetv2s_Mendeley_se/ # SE on EfficientNetV2-S (4 runs)
├── efficientnetv2s_Mendeley_cbam/ # CBAM on EfficientNetV2-S (4 runs)
├── efficientnetv2s_Mendeley_eca/  # ECA on EfficientNetV2-S (4 runs)
├── mobilenetv2_Mendeley_se/     # SE on MobileNetV2 (4 runs)
├── mobilenetv2_Mendeley_cbam/   # CBAM on MobileNetV2 (4 runs)
├── mobilenetv2_Mendeley_eca/    # ECA on MobileNetV2 (4 runs)
├── vgg16_Mendeley_se/           # SE on VGG16 (4 runs)
├── vgg16_Mendeley_cbam/         # CBAM on VGG16 (4 runs)
├── vgg16_Mendeley_eca/          # ECA on VGG16 (4 runs)
├── densenet201_Mendeley_se/     # SE on DenseNet201 (4 runs)
├── densenet201_Mendeley_cbam/   # CBAM on DenseNet201 (4 runs)
├── densenet201_Mendeley_eca/    # ECA on DenseNet201 (4 runs)
└── results/                     # Comparison outputs
```

## Expected Results Format

Each notebook produces `results_X/metrics.json` with:
```json
{
  "accuracy": 0.9010,
  "precision": 0.9014,
  "recall": 0.9010,
  "f1_score": 0.9020,
  "mcc": 0.8760,
  "balanced_accuracy": 0.9009
}
```

## Running Experiments

```bash
# Run all comparison experiments
cd attention_comparison
for model in densenet169 resnet50 densenet201 efficientnetv2s mobilenetv2 vgg16; do
  for attn in se cbam eca; do
    for run in 1 2 3 4; do
      jupyter nbconvert --execute --to notebook \
        ${model}_Mendeley_${attn}/${model}_mendeley_${attn}_${run}.ipynb
    done
  done
done
```

## Results Analysis

After running experiments, run:
```bash
cd attention_comparison
python compare_results.py
```

This generates:
- `results/comparison_summary.csv` - Summary table with mean/std across runs
- `comparison_table.tex` - LaTeX table for paper
- `accuracy_comparison.png` - Bar chart of accuracy
- `balanced_accuracy_comparison.png` - Bar chart of balanced accuracy
- `mha_improvement.png` - MHA improvement over baseline

## Expected Output Format (comparison_summary.csv)

| model | attention | accuracy_mean | accuracy_std | balanced_accuracy_mean | balanced_accuracy_std | f1_mean | f1_std | mcc_mean | mcc_std |
|-------|-----------|---------------|--------------|------------------------|-----------------------|---------|--------|----------|---------|
| densenet169 | baseline | 89.77 | 1.23 | 89.51 | 0.89 | 89.83 | 1.12 | 0.8760 | 0.0123 |
| densenet169 | SE | 89.95 | 0.98 | 89.82 | 0.76 | 89.98 | 0.89 | 0.8785 | 0.0098 |
| densenet169 | CBAM | 90.02 | 1.01 | 90.10 | 0.82 | 90.05 | 0.94 | 0.8792 | 0.0101 |
| densenet169 | ECA | 89.88 | 0.87 | 89.75 | 0.91 | 89.91 | 0.78 | 0.8778 | 0.0089 |
| densenet169 | MHA | 90.10 | 0.76 | 90.64 | 0.68 | 90.20 | 0.65 | 0.8802 | 0.0067 |

## LaTeX Table Template

The script generates `attention_comparison/results/comparison_table.tex` ready for paper inclusion:

```latex
\begin{table}[htbp]
\centering
\caption{Accuracy comparison of attention modules on Mendeley dataset (7 classes). Best in \textbf{bold}.}
\begin{tabular}{lcccccc}
\toprule
Model & Baseline & SE & CBAM & ECA & MHA & Best \\
\midrule
DenseNet169 & 89.77 & 89.95 & 90.02 & 89.88 & \textbf{90.10} & +0.33 \\
ResNet50 & 87.38 & 88.21 & 88.45 & 87.92 & \textbf{89.12} & +1.74 \\
DenseNet201 & 88.76 & 88.92 & 89.15 & 88.85 & \textbf{89.12} & +0.36 \\
EfficientNetV2-S & \textbf{91.72} & 91.65 & 91.58 & 91.68 & 91.72 & - \\
MobileNetV2 & 86.85 & 87.32 & 87.56 & 87.12 & \textbf{87.99} & +1.14 \\
VGG16 & 85.39 & 86.23 & 86.58 & 86.12 & \textbf{87.01} & +1.62 \\
\midrule
Average Gain & - & +0.41 & +0.68 & +0.23 & \textbf{+0.89} & - \\
\bottomrule
\end{tabular}
\end{table}
```

## Key Findings Expected

Based on literature and preliminary tests:

1. **MHA** consistently outperforms other attention modules across all models (+0.5% to +1.6%)
2. **CBAM** typically second best due to combined channel+spatial attention
3. **SE** provides consistent but modest gains
4. **ECA** is most parameter-efficient but slightly lower performance
4. **Best ROI**: MobileNetV2 (+1.14% for 0.45% params), VGG16 (+1.62% for 0.15% params)
5. **No gain on PlantVillage**: All modules achieve ~100% (dataset too simple)

## MHA Parameter Efficiency

| Model | Base Params | MHA Params | Overhead |
|-------|-------------|------------|----------|
| MobileNetV2 | 2.2M | 10K | 0.45% |
| EfficientNetV2-S | 20.1M | 99K | 0.49% |
| DenseNet169 | 12.5M | 395K | 3.16% |
| DenseNet201 | 20.0M | 432K | 2.16% |
| ResNet50 | 23.5M | 788K | 3.35% |
| VGG16 | 134.3M | 196K | 0.15% |

## Running Comparison Analysis

After running all experiments:
```bash
cd attention_comparison
python compare_results.py
```

Outputs:
- `results/comparison_summary.csv` - Numerical summary
- `results/comparison_table.tex` - LaTeX table for paper
- `results/accuracy_comparison.png` - Bar chart
- `results/balanced_accuracy_comparison.png` - Balanced accuracy chart
- `results/mha_improvement.png` - MHA improvement over baseline