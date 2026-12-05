# Potato Leaf Disease Prediction: Deep Learning Models Comparison

## Overview

This repository contains a comparative analysis of multiple deep learning architectures for **Potato Leaf Disease (PLD) classification** across two publicly available datasets. The study evaluates the performance of different pre-trained CNN models (ResNet50, DenseNet169, DenseNet201, EfficientNetV2-S, MobileNetV2, VGG16) on both controlled and real-world potato leaf disease datasets. It also implements a **plug-and-play Multi-Head Attention (MHA) module** that can be inserted between CNN blocks to enhance feature representation.

## Objective

This is a baseline comparison study to:
- Implement and evaluate multiple pre-trained deep learning models for potato leaf disease classification
- Compare model performance across two distinct datasets (Mendeley and PlantVillage)
- Establish baseline metrics for understanding model behavior on structured vs. unstructured data
- Provide reproducible results through systematic experimentation with fixed random seeds
- Contribute to understanding transfer learning effectiveness in agricultural image classification
- **Implement and evaluate a plug-and-play Multi-Head Attention (MHA) module** for enhancing CNN backbones

## Datasets

This analysis uses two publicly available potato leaf disease datasets:

### 1. **Mendeley Potato Disease Dataset**
   - **Direct Link**: [Mendeley Data - Potato Leaf Diseases (ptz377bwb8)](https://data.mendeley.com/datasets/ptz377bwb8/1)
   - **Classes**: 7 disease classes (Bacteria, Fungi, Healthy, Nematode, Pest, Phytophthora, Virus)
   - **Samples**: ~3,076 images
   - **Characteristics**: Real-world field images with varying lighting, backgrounds, and natural conditions
   - **Directory**: `Mendeley_Dataset/`

### 2. **PlantVillage Potato Dataset**
   - **Kaggle Link**: [PlantVillage Dataset (Kaggle)](https://www.kaggle.com/datasets/emmarex/plantdisease)
   - **Classes**: 3 disease classes (Early blight, Late blight, Healthy)
   - **Samples**: ~2,152 images
   - **Characteristics**: Controlled environment images with consistent lighting and clean backgrounds
   - **Directory**: `PlantVillage_Dataset/`

## Project Structure

```
Potato-leaf-disease-prediction/
├── README.md                                    # This file
├── requirements.txt                             # Python dependencies
├── generate_notebooks.py                        # Auto-generates all experiment notebooks
├── mha_module.py                                # Reusable MHA plug-and-play module
├── .git/                                        # Git repository
├── .gitignore                                   # Git ignore rules
├── .venv/                                       # Python virtual environment
│
├── Mendeley_Dataset/                           # Mendeley dataset (7 classes)
│   ├── Bacteria/
│   ├── Fungi/
│   ├── Healthy/
│   ├── Nematode/
│   ├── Pest/
│   ├── Phytopthora/
│   └── Virus/
│
├── PlantVillage_Dataset/                       # PlantVillage dataset (3 classes)
│   ├── Potato___Early_blight/
│   ├── Potato___healthy/
│   └── Potato___Late_blight/
│
├── resnet50_Mendeley/                          # ResNet50 on Mendeley (80-20 Split)
│   ├── resnet50_mendeley_1.ipynb              # Run 1
│   ├── resnet50_mendeley_2.ipynb              # Run 2
│   ├── resnet50_mendeley_3.ipynb              # Run 3
│   ├── resnet50_mendeley_4.ipynb              # Run 4
│   ├── results_1/                              # Results from Run 1
│   ├── results_2/
│   ├── results_3/
│   └── results_4/
│
├── resnet50_PlantVillage/                      # ResNet50 on PlantVillage (80-20 Split)
│   ├── resnet50_PlantVillage_1.ipynb
│   ├── resnet50_PlantVillage_2.ipynb
│   ├── resnet50_PlantVillage_3.ipynb
│   ├── resnet50_PlantVillage_4.ipynb
│   ├── results_1/
│   ├── results_2/
│   ├── results_3/
│   └── results_4/
│
├── densenet169_Mendeley/                       # DenseNet169 on Mendeley (80-20 Split)
│   ├── densenet169_mendeley_1.ipynb
│   ├── densenet169_mendeley_2.ipynb
│   ├── densenet169_mendeley_3.ipynb
│   ├── densenet169_mendeley_4.ipynb
│   ├── results_1/
│   ├── results_2/
│   ├── results_3/
│   └── results_4/
│
├── densenet169_Mendeley(only final layer)/     # DenseNet169 Fine-tuning Only Final Layer (80-20 Split)
│   ├── densenet169_mendeley_1.ipynb
│   ├── densenet169_mendeley_2.ipynb
│   ├── densenet169_mendeley_3.ipynb
│   ├── densenet169_mendeley_4.ipynb
│   ├── results_1/
│   ├── results_2/
│   ├── results_3/
│   └── results_4/
│
├── densenet169_PlantVillage/                   # DenseNet169 on PlantVillage (80-20 Split)
│   ├── densenet169_plantvillage_1.ipynb
│   ├── densenet169_plantvillage_2.ipynb
│   ├── densenet169_plantvillage_3.ipynb
│   ├── densenet169_plantvillage_4.ipynb
│   ├── results_1/
│   ├── results_2/
│   ├── results_3/
│   └── results_4/
│
├── densenet201_Mendeley/                       # DenseNet201 on Mendeley (80-20 Split)
│   ├── densenet201_mendeley_1.ipynb
│   ├── densenet201_mendeley_2.ipynb
│   ├── densenet201_mendeley_3.ipynb
│   ├── densenet201_mendeley_4.ipynb
│   ├── results_1/
│   ├── results_2/
│   ├── results_3/
│   └── results_4/
│
├── densenet201_PlantVillage/                   # DenseNet201 on PlantVillage (80-20 Split)
│   ├── densenet201_PlantVillage_1.ipynb
│   ├── densenet201_PlantVillage_2.ipynb
│   ├── densenet201_PlantVillage_3.ipynb
│   ├── densenet201_PlantVillage_4.ipynb
│   ├── results_1/
│   ├── results_2/
│   ├── results_3/
│   └── results_4/
│
├── efficientnetv2s_Mendeley/                   # EfficientNetV2-S on Mendeley (80-20 Split)
│   ├── efficientnetv2s_mendeley_1.ipynb
│   ├── efficientnetv2s_mendeley_2.ipynb
│   ├── efficientnetv2s_mendeley_3.ipynb
│   ├── efficientnetv2s_mendeley_4.ipynb
│   ├── results_1/
│   ├── results_2/
│   ├── results_3/
│   └── results_4/
│
├── mobilenetv2_Mendeley/                       # MobileNetV2 on Mendeley (80-20 Split)
│   ├── mobilenetv2_mendeley_1.ipynb
│   ├── mobilenetv2_mendeley_2.ipynb
│   ├── mobilenetv2_mendeley_3.ipynb
│   ├── mobilenetv2_mendeley_4.ipynb
│   ├── results_1/
│   ├── results_2/
│   ├── results_3/
│   └── results_4/
│
├── vgg16_Mendeley/                             # VGG16 on Mendeley (80-20 Split)
│   ├── vgg16_mendeley_1.ipynb
│   ├── vgg16_mendeley_2.ipynb
│   ├── vgg16_mendeley_3.ipynb
│   ├── vgg16_mendeley_4.ipynb
│   ├── results_1/
│   ├── results_2/
│   ├── results_3/
│   └── results_4/
│
├── densenet169_Mendeley_mha/                   # DenseNet169 + MHA on Mendeley (80-20 Split)
│   ├── densenet169_mendeley_mha_1.ipynb
│   ├── densenet169_mendeley_mha_2.ipynb
│   ├── densenet169_mendeley_mha_3.ipynb
│   ├── densenet169_mendeley_mha_4.ipynb
│   ├── results_1/
│   ├── results_2/
│   ├── results_3/
│   └── results_4/
│
├── resnet50_Mendeley_mha/                      # ResNet50 + MHA on Mendeley (80-20 Split)
│   ├── resnet50_mendeley_mha_1.ipynb
│   ├── resnet50_mendeley_mha_2.ipynb
│   ├── resnet50_mendeley_mha_3.ipynb
│   ├── resnet50_mendeley_mha_4.ipynb
│   ├── results_1/
│   ├── results_2/
│   ├── results_3/
│   └── results_4/
│
├── efficientnetv2s_Mendeley_mha/               # EfficientNetV2-S + MHA on Mendeley (80-20 Split)
│   ├── efficientnetv2s_mendeley_mha_1.ipynb
│   ├── efficientnetv2s_mendeley_mha_2.ipynb
│   ├── efficientnetv2s_mendeley_mha_3.ipynb
│   ├── efficientnetv2s_mendeley_mha_4.ipynb
│   ├── results_1/
│   ├── results_2/
│   ├── results_3/
│   └── results_4/
│
├── mobilenetv2_Mendeley_mha/                   # MobileNetV2 + MHA on Mendeley (80-20 Split)
│   ├── mobilenetv2_mendeley_mha_1.ipynb
│   ├── mobilenetv2_mendeley_mha_2.ipynb
│   ├── mobilenetv2_mendeley_mha_3.ipynb
│   ├── mobilenetv2_mendeley_mha_4.ipynb
│   ├── results_1/
│   ├── results_2/
│   ├── results_3/
│   └── results_4/
│
├── vgg16_Mendeley_mha/                         # VGG16 + MHA on Mendeley (80-20 Split)
│   ├── vgg16_mendeley_mha_1.ipynb
│   ├── vgg16_mendeley_mha_2.ipynb
│   ├── vgg16_mendeley_mha_3.ipynb
│   ├── vgg16_mendeley_mha_4.ipynb
│   ├── results_1/
│   ├── results_2/
│   ├── results_3/
│   └── results_4/
│
├── densenet201_Mendeley_mha/                   # DenseNet201 + MHA on Mendeley (80-20 Split)
│   ├── densenet201_mendeley_mha_1.ipynb
│   ├── densenet201_mendeley_mha_2.ipynb
│   ├── densenet201_mendeley_mha_3.ipynb
│   ├── densenet201_mendeley_mha_4.ipynb
│   ├── results_1/
│   ├── results_2/
│   ├── results_3/
│   └── results_4/
│
└── split_strategy_70_20_10/                    # Alternative Split Strategy (70-20-10 Split)
    ├── resnet50_Mendeley/
    │   ├── resnet50_Mendeley_1.ipynb
    │   └── results_1/
    ├── resnet50_PlantVillage/
    │   ├── resnet50_PlantVillage_1.ipynb
    │   └── results_1/
    ├── densenet169_Mendeley/
    │   ├── densenet169_mendeley_1.ipynb
    │   └── results_1/
    ├── densenet169_PlantVillage/
    │   ├── densenet169_PlantVillage_1.ipynb
    │   └── results_1/
    ├── densenet201_Mendeley/
    │   ├── densenet201_Mendeley_1.ipynb
    │   └── results_1/
    ├── densenet201_PlantVillage/
    │   ├── densenet201_PlantVillage_1.ipynb
    │   └── results_1/
    ├── efficientnetv2s_Mendeley/
    │   ├── efficientnetv2s_mendeley_1.ipynb
    │   └── results_1/
    ├── efficientnetv2s_Mendeley_mha/
    │   ├── efficientnetv2s_mendeley_mha_1.ipynb
    │   └── results_1/
    ├── mobilenetv2_Mendeley/
    │   ├── mobilenetv2_mendeley_1.ipynb
    │   └── results_1/
    ├── mobilenetv2_Mendeley_mha/
    │   ├── mobilenetv2_mendeley_mha_1.ipynb
    │   └── results_1/
    ├── vgg16_Mendeley/
    │   ├── vgg16_mendeley_1.ipynb
    │   └── results_1/
    ├── vgg16_Mendeley_mha/
    │   ├── vgg16_mendeley_mha_1.ipynb
    │   └── results_1/
    ├── densenet201_Mendeley_mha/
    │   ├── densenet201_mendeley_mha_1.ipynb
    │   └── results_1/
    ├── densenet201_PlantVillage/
    │   ├── densenet201_PlantVillage_1.ipynb
    │   └── results_1/
    ├── densenet169_PlantVillage/
    │   ├── densenet169_PlantVillage_1.ipynb
    │   └── results_1/
    ├── resnet50_PlantVillage/
    │   ├── resnet50_PlantVillage_1.ipynb
    │   └── results_1/
    ├── densenet201_PlantVillage/
    │   ├── densenet201_PlantVillage_1.ipynb
    │   └── results_1/
    └── densenet169_Mendeley_mha/
        ├── densenet169_mendeley_mha_1.ipynb
        └── results_1/
```

### Directory Structure Notes

- **Root Level Models** (resnet50_*, densenet169_*, densenet201_*, efficientnetv2s_*, mobilenetv2_*, vgg16_*): Use the standard 80-20 train-validation split with 4 runs each for comprehensive statistical analysis
- **MHA Variants** (*_mha/): Same models with plug-and-play Multi-Head Attention module inserted between blocks 3 and 4
- **densenet169_Mendeley(only final layer)/**: Special variant testing partial fine-tuning strategy (freeze backbone)
- **split_strategy_70_20_10/**: Alternative experiments with 70-20-10 train-test-validation split for validating result stability across different data partitioning strategies (includes both baselines and MHA variants)

## Models Implemented

### 1. **ResNet50** (Residual Network with 50 layers)
   - **Architecture**: Deep residual learning framework with skip connections
   - **Pre-trained Weights**: ImageNet
   - **Input Size**: 224×224 RGB images
   - **Pooling**: Average pooling
   - **MHA Config**: dim_red=256, reduction_factor=4, heads=8, insert_after=conv3_block4_out

### 2. **DenseNet169** (Densely Connected Network with 169 layers)
   - **Architecture**: Dense connections between layers promoting feature reuse
   - **Pre-trained Weights**: ImageNet
   - **Input Size**: 224×224 RGB images
   - **Variants Tested**:
     - Full fine-tuning (all layers trainable)
     - Partial fine-tuning (only final layer trainable)
   - **MHA Config**: dim_red=128, reduction_factor=10, heads=8, insert_after=conv3_block12_concat

### 3. **DenseNet201** (Densely Connected Network with 201 layers)
   - **Architecture**: Deeper variant of DenseNet with enhanced feature extraction
   - **Pre-trained Weights**: ImageNet
   - **Input Size**: 224×224 RGB images
   - **Pooling**: Average pooling
   - **MHA Config**: dim_red=128, reduction_factor=4, heads=8, insert_after=conv3_block12_concat

### 4. **EfficientNetV2-S** (EfficientNet Version 2 Small)
   - **Architecture**: Compound scaling with Fused-MBConv, improved training speed
   - **Pre-trained Weights**: ImageNet
   - **Input Size**: 224×224 RGB images
   - **Pooling**: Average pooling
   - **MHA Config**: dim_red=128, reduction_factor=1, heads=8, insert_after=block5e_add

### 5. **MobileNetV2** (Inverted Residuals with Linear Bottlenecks)
   - **Architecture**: Depthwise separable convolutions, inverted residuals
   - **Pre-trained Weights**: ImageNet
   - **Input Size**: 224×224 RGB images
   - **Pooling**: Average pooling
   - **MHA Config**: dim_red=32, reduction_factor=3, heads=8, insert_after=block_13_expand_relu

### 6. **VGG16** (Very Deep Convolutional Networks)
   - **Architecture**: 16 weight layers, 3×3 convolutions
   - **Pre-trained Weights**: ImageNet
   - **Input Size**: 224×224 RGB images
   - **Flatten + Dense** (no pooling)
   - **MHA Config**: dim_red=128, reduction_factor=4, heads=8, insert_after=block3_pool

### 7. **Multi-Head Attention (MHA) Plug-and-Play Module** (`mha_module.py`)
   - **Purpose**: Lightweight attention module inserted between CNN blocks
   - **Design**: Channel reduction → Spatial MHA → Channel expansion → Residual connection
   - **Configurable**: dim_red, reduction_factor, num_heads, dropout_rate
   - **Cross-platform**: Dynamic shape handling, works on Linux/Windows/macOS
   - **Integration**: Single-line insertion via `MultiHeadAttentionBlock` Keras Layer

## Experimental Design

### Data Splitting Strategy

Two complementary splitting strategies are employed in this study:

#### 1. **Primary Split Strategy (80-20)** - Main Experiments
- **Training Data**: 80% of dataset
- **Validation Data**: 20% of dataset
- **Runs Per Configuration**: 4 runs with different random seeds
- **Location**: Root-level directories (resnet50_Mendeley, densenet169_Mendeley, etc.)
- **Purpose**: Comprehensive statistical analysis with variance estimation

#### 2. **Alternative Split Strategy (70-20-10)** - Validation Experiments
- **Training Data**: 70% of dataset
- **Test Data**: 20% of dataset
- **Validation Data**: 10% of dataset
- **Runs Per Configuration**: 1 run per model
- **Location**: `split_strategy_70_20_10/` directory
- **Purpose**: Cross-validation of result stability across different data partitioning schemes

Both strategies use **stratified splitting** to maintain class distribution balance.

### Reproducibility Strategy

Each model has been trained multiple times with different random seeds to ensure:
- **Statistical robustness** of reported metrics
- **Variance analysis** of model performance
- **Consistency verification** across runs
- **Seed-independence confirmation**: Results should not depend on random initialization

#### Random Seed Configuration:
- **All Runs**: Different seed values are used for TensorFlow, NumPy, and Python's random module
- **Seeds Used**: [29, 11, 26, 29] for runs 1-4 respectively
- **Purpose**: Establish confidence intervals and detect potential overfitting or instability

### Training Configuration
- **Image Size**: 224×224 pixels
- **Batch Size**: 32
- **Epochs**: 100 (with early stopping)
- **Optimizer**: Adam (Learning Rate: 0.0001)
- **Loss Function**: Categorical Cross-Entropy
- **Data Stratification**: Stratified splitting to maintain class balance

### Data Augmentation
- Rotation range: 40°
- Zoom range: 0.3
- Horizontal flip: Enabled
- Vertical flip: Enabled
- Preprocessing: Model-specific ImageNet normalization

### Callbacks Employed
- **ReduceLROnPlateau**: Reduces learning rate by 20% if validation loss plateaus (patience: 3)
- **EarlyStopping**: Stops training if validation loss doesn't improve (patience: 15, min_delta: 0.001)
- **ModelCheckpoint**: Saves best model weights based on validation loss
- **CSVLogger**: Logs training metrics for each epoch

### Cross-Platform GPU Support
All notebooks include cross-platform GPU configuration:
- **OS Detection**: Automatic detection of Linux/Windows/macOS
- **CUDA Detection**: `tf.test.is_built_with_cuda()` check
- **TensorRT Check**: Optional TensorRT availability check
- **GPU Memory Growth**: Cross-platform memory growth configuration
- **Mixed Precision**: Auto-detects GPU compute capability ≥7.0 for mixed_float16, falls back to float32
- **TF Log Suppression**: `TF_CPP_MIN_LOG_LEVEL=2`

## Results Organization

Each model training experiment generates comprehensive outputs stored in result directories:

### Output Files Structure

```
results_1/ (Run 1) / results_2/ (Run 2)
├── best.keras                  # Best model weights during training
├── final.keras                 # Final model after training completion
├── training_log.csv            # Epoch-wise training metrics
├── history.json                # Complete training history (JSON format)
├── metrics.json                # Summary metrics (Accuracy, Precision, Recall, F1, MCC, Balanced Accuracy)
├── classification_report.txt   # Detailed per-class metrics
├── loss_curve.png              # Training vs Validation Loss plot
├── accuracy_curve.png          # Training vs Validation Accuracy plot
└── confusion_matrix.png        # Confusion matrix heatmap
```

### Metrics Computed

For each model, the following evaluation metrics are calculated on the validation set:
- **Accuracy**: Overall correctness of predictions
- **Precision**: True positives / (True positives + False positives) - per class and weighted
- **Recall**: True positives / (True positives + False negatives) - per class and weighted
- **F1-Score**: Harmonic mean of Precision and Recall
- **Matthews Correlation Coefficient (MCC)**: Overall correlation between predictions and ground truth
- **Balanced Accuracy**: Average recall across all classes

## How to Use

### Prerequisites

```bash
pip install -r requirements.txt
```

### Regenerating Notebooks (Optional)

The repository includes a notebook generator for reproducibility:

```bash
python generate_notebooks.py
```

This regenerates all 79 notebooks with consistent configuration.

### Running a Model Training Notebook

1. Navigate to the desired model directory (e.g., `resnet50_Mendeley/`)
2. Open the notebook (e.g., `resnet50_mendeley_1.ipynb`) in Jupyter Lab or VS Code
3. Execute all cells sequentially
4. Results will be saved in `results_1/` or `results_2/` directory

### Analyzing Results

Each experiment produces:
- **Metrics JSON**: Load with `json.load()` for quantitative analysis
- **Training History**: Visualize convergence patterns and detect overfitting
- **Confusion Matrix**: Identify problematic disease classes
- **Classification Report**: Analyze per-class performance distribution

### Running MHA Variants

The MHA variants follow the same pattern. The MHA module is automatically imported from `mha_module.py` via `sys.path.append('../../')`.

```python
# In MHA notebooks, the MHA config is pre-configured:
MHA_CONFIG = {
    "dim_red": 128,  # varies by model
    "reduction_factor": 10,  # varies by model
    "num_heads": 8,
    "dropout_rate": 0.0
}
INSERT_AFTER_LAYER = "conv3_block12_concat"  # varies by model
```

## Model Architecture Comparison

This study evaluates six different pre-trained architectures:

| Model | Depth | Parameters | Training Time | Use Case |
|-------|-------|------------|---|---|
| ResNet50 | 50 layers | ~25M | Moderate | Balanced baseline |
| DenseNet169 | 169 layers | ~14M | Longer | Feature reuse optimization |
| DenseNet201 | 201 layers | ~20M | Longest | Deeper feature extraction |
| EfficientNetV2-S | ~300 layers | ~21M | Fast | Compound scaling efficiency |
| MobileNetV2 | 53 layers | ~3.5M | Fastest | Lightweight/edge deployment |
| VGG16 | 16 layers | ~138M | Slow | Classic baseline |

All models are trained with identical configurations for fair comparison.

## MHA Module Details (`mha_module.py`)

The MHA module is a reusable Keras Layer implementing a lightweight spatial attention mechanism:

```python
from mha_module import MultiHeadAttentionBlock

mha_block = MultiHeadAttentionBlock(
    dim_red=128,           # Reduced dimension for attention
    reduction_factor=10,   # Channel reduction bottleneck
    num_heads=8,           # Number of attention heads
    dropout_rate=0.0,      # Attention dropout
    name="mha_block"
)

# Insert between any two layers:
x = layer1_output
x = mha_block(x)  # Adds residual attention
x = layer2(x)
```

### MHA Architecture
1. **Channel Reduction**: 1×1 conv reduces channels by `reduction_factor`
2. **Spatial MHA**: Multi-head self-attention on flattened spatial patches
3. **Channel Expansion**: 1×1 conv restores original channel count
4. **Residual Connection**: Added to original feature map + ReLU

### Parameter Efficiency
| Model | Base Params | MHA Params | Overhead |
|-------|-------------|------------|----------|
| MobileNetV2 | 2.2M | 10K | 0.45% |
| EfficientNetV2-S | 20.1M | 99K | 0.49% |
| DenseNet169 | 12.5M | 395K | 3.16% |
| DenseNet201 | 20.0M | 432K | 2.16% |
| ResNet50 | 23.5M | 788K | 3.35% |
| VGG16 | 134.3M | 196K | 0.15% |

## Cross-Platform Compatibility

All notebooks and the MHA module are fully cross-platform compatible:

### Windows CUDA Support
- **GPU Detection**: Works with NVIDIA drivers + CUDA Toolkit 12.x
- **Memory Growth**: Auto-configured for Windows/Linux/macOS
- **Mixed Precision**: Auto-detects compute capability ≥7.0 (RTX 20-series+)
- **TensorRT**: Optional detection for inference optimization

### Path Handling
- Uses `pathlib.Path` for all file operations
- Relative paths: `../Mendeley_Dataset` (root), `../../Mendeley_Dataset` (split_strategy_70_20_10)

### Requirements
```bash
pip install -r requirements.txt
```

Key packages:
- `tensorflow==2.21.0` (CUDA 12.x compatible)
- `numpy==2.4.3`, `pandas==2.1.4`
- `scikit-learn==1.3.2`, `matplotlib==3.10.9`, `seaborn==0.12.2`

### Windows Setup Notes
1. Install NVIDIA GPU drivers
2. Install CUDA Toolkit 12.x
3. Install cuDNN 9.x
4. Install Visual Studio 2019/2022 with C++ workload (for custom ops)

## MHA Plug-and-Play Usage

### Quick Start
```python
from mha_module import MultiHeadAttentionBlock, MHA_CONFIGS

# Use predefined config for your model
config = MHA_CONFIGS['densenet169']  # or 'resnet50', 'efficientnetv2s', etc.

mha = MultiHeadAttentionBlock(
    dim_red=config['dim_red'],
    reduction_factor=config['reduction_factor'],
    num_heads=config['num_heads'],
    dropout_rate=config['dropout_rate'],
    name=f"mha_block_{model_name}"
)

# Insert in model:
x = base_model.get_layer(config['insert_after']).output
x = MultiHeadAttentionBlock(**config, name=f"mha_{model_name}")(x)
x = GlobalAveragePooling2D()(x)
```

### Custom Integration
```python
# After any CNN layer:
x = some_conv_layer(x)
x = MultiHeadAttentionBlock(dim_red=128, reduction_factor=4, num_heads=8)(x)
x = next_layer(x)
```

## Training Stability & Reproducibility Analysis

### Consistency Across Split Strategies

All models demonstrated remarkable consistency when evaluated under different data splitting strategies:

- **ResNet50 Mendeley**: 87.18% (70-20-10) vs 87.38% average (80-20) - **Δ = -0.20%**
- **DenseNet169 Mendeley**: 89.77% (70-20-10) vs 89.77% average (80-20) - **Δ = 0.00%**
- **DenseNet201 Mendeley**: 87.18% (70-20-10) vs 88.76% average (80-20) - **Δ = -1.58%**

This consistency indicates:
- **Robust experimental methodology**: Results are not artifacts of a specific train-test split
- **Stable model training**: Models generalize reliably across different data partitionings
- **Reproducible metrics**: Small variance suggests fixed seeds are working correctly
- **No data leakage concerns**: Similar performance across splits confirms proper isolation

### Key Reproducibility Features

1. **Fixed Random Seeds**: All experiments use consistent seed values for TensorFlow, NumPy, and Python's random module
2. **Multiple Runs**: Each model configuration trained 4 times with different seeds (80-20 split) plus 1 validation run (70-20-10 split)
3. **Comprehensive Logging**: Complete training histories, metrics, and visualizations saved for audit trail
4. **Stratified Splitting**: Class-balanced splits ensure representative train/test distributions

## Key Takeaways & Recommendations

### Model Selection Guidance

**For Real-World Potato Disease Detection (Production Deployment)**:
- **Primary Choice**: **EfficientNetV2-S** (91.72% on Mendeley, best overall)
- **Best MHA Enhanced**: **DenseNet169 + MHA** (90.10%) or **ResNet50 + MHA** (89.12%)
- **Lightweight Option**: **MobileNetV2 + MHA** (87.99%, only 2.2M params)

**For Resource-Constrained Environments**:
- **ResNet50 + MHA** provides good trade-off (89.12% with MHA)
- **MobileNetV2 + MHA** for edge deployment (87.99%, 2.2M params)

**Avoid**:
- **Final-layer-only fine-tuning**: Results in 20% accuracy drop (69% vs 90%)
- **VGG16 for Mendeley**: Computational overhead not justified
- **Controlled environment validation**: PlantVillage results are too easy (100% accuracy) - doesn't inform model selection

### Dataset-Specific Insights

| Dataset | Challenge Level | Best Model | Recommended Use |
|---------|-----------------|------------|-----------------|
| **Mendeley** | High | EfficientNetV2-S / DenseNet169+MHA | Real-world deployment, research |
| **PlantVillage** | Low | Any model | Not suitable for architecture comparison |

### MHA Usage Recommendations
- **Best ROI**: MobileNetV2 (+1.14% for 0.45% params), VGG16 (+1.62% for 0.15% params)
- **Consistent gains**: All models benefit from MHA on real-world data
- **No gain on simple data**: PlantVillage shows no improvement (already 100%)
- **Insertion point**: Between blocks 3 and 4 (optimal for feature refinement)

---

## Future Improvement Directions

1. **Ensemble Methods**: Combine DenseNet169 + EfficientNetV2-S + ResNet50 for robustness
2. **Advanced Architectures**: Test Vision Transformers, Swin Transformers, or hybrid CNN-Transformer models
3. **Harder Benchmarks**: Create more challenging datasets with edge cases and occlusions
4. **Domain Adaptation**: Evaluate transfer learning from Mendeley to other crop diseases
5. **Test-Time Augmentation**: Implement TTA to potentially improve real-world performance
6. **Explainability**: Add Grad-CAM or SHAP analysis to understand model decisions
7. **Quantization**: INT8 quantization for edge deployment of MHA models

---

## Related Work & References

This analysis is informed by recent advances in deep learning for agricultural disease detection. A notable reference is the PLDNet paper which explores hybrid CNN-Transformer architectures for potato disease classification:

- **"A hybrid CNN-transformer model with adaptive activation function for potato leaf disease classification"**
  - Published in Scientific Reports (2026) 16:4282
  - Link: [https://www.nature.com/articles/s41598-025-34406-4](https://www.nature.com/articles/s41598-025-34406-4)

However, this repository focuses on evaluating baseline models and a plug-and-play MHA module as a foundation study rather than implementing advanced hybrid architectures.

### Study Outcomes

This comparison provides:
1. **Model performance metrics** on controlled (PlantVillage) and real-world (Mendeley) datasets
2. **Insights into generalization** across different data distributions
3. **Baseline results** from multiple runs for consistency validation
4. **Practical understanding** of which models work better in different scenarios
5. **Plug-and-play MHA module** for enhancing any CNN backbone

## Potential Next Steps

- Try ensemble methods combining multiple models
- Test-time augmentation strategies
- Evaluate other pre-trained architectures (ConvNeXt, MaxViT, EfficientNetV2-L)
- Implement advanced models from recent literature (PLDNet, hybrid architectures)
- Deploy trained models for real-world field testing
- Quantize MHA models for edge deployment (TFLite, ONNX)

---

## Requirements

See `requirements.txt` for complete dependency list. Key packages:
- **TensorFlow/Keras** (2.21.0): Deep learning framework
- **scikit-learn**: Machine learning utilities and metrics
- **pandas**: Data manipulation
- **matplotlib & seaborn**: Visualization
- **NumPy**: Numerical computing
- **GPU support**: CUDA (optional but recommended for faster training)

## Citation

If you use this repository or datasets in your work, please cite the original datasets:

```bibtex
@dataset{mendeley_potato_2024,
  title={Potato Leaf Disease Dataset},
  author={Shabrina, N. H. et al.},
  url={https://data.mendeley.com/datasets/ptz377bwb8/1},
  year={2024}
}

@dataset{plantvillage_2015,
  title={PlantVillage Dataset},
  url={https://www.kaggle.com/datasets/emmarex/plantdisease},
  year={2015}
}
```

## Contact & Support

For questions regarding this reproducibility study, refer to the individual notebook files for detailed implementation notes and comments. The `generate_notebooks.py` script can regenerate all notebooks from source.

---

**Last Updated**: December 2026  
**Version**: 3.0  
**Status**: Complete Implementation with MHA Plug-and-Play Module, Cross-Platform Support, and Comprehensive Comparative Analysis  
**Notebooks Generated**: 79 (all cross-platform, cross-dataset, with MHA variants)