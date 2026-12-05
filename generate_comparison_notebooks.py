#!/usr/bin/env python3
"""
Generate comparison notebooks for SE, CBAM, and ECA attention modules.
This script generates notebooks for comparing existing plug-and-play attention modules
against our MHA module.
"""

import json
import os
from pathlib import Path

# Base configuration
BASE_CONFIG = {
    "SEEDS": [29, 11, 26, 29],
    "IMAGE_SIZE": [224, 224],
    "BATCH_SIZE": 32,
    "EPOCHS": 100,
    "LEARNING_RATE": 0.0001,
}

# Model configurations with attention module insertion points
MODELS = {
    "densenet169": {
        "import": "from tensorflow.keras.applications import DenseNet169",
        "class": "DenseNet169",
        "preprocess": "from tensorflow.keras.applications.densenet import preprocess_input",
        "pooling": "None",
        "base_path_80_20": "..",
        "base_path_70_10_20": "../..",
        "insert_after": "conv3_block12_concat"
    },
    "resnet50": {
        "import": "from tensorflow.keras.applications import ResNet50",
        "class": "ResNet50",
        "preprocess": "from tensorflow.keras.applications.resnet import preprocess_input",
        "pooling": "None",
        "base_path_80_20": "..",
        "base_path_70_10_20": "../..",
        "insert_after": "conv3_block4_out"
    },
    "densenet201": {
        "import": "from tensorflow.keras.applications import DenseNet201",
        "class": "DenseNet201",
        "preprocess": "from tensorflow.keras.applications.densenet import preprocess_input",
        "pooling": "None",
        "base_path_80_20": "..",
        "base_path_70_10_20": "../..",
        "insert_after": "conv3_block12_concat"
    },
    "efficientnetv2s": {
        "import": "from tensorflow.keras.applications import EfficientNetV2S",
        "class": "EfficientNetV2S",
        "preprocess": "from tensorflow.keras.applications.efficientnet import preprocess_input",
        "pooling": "'avg'",
        "base_path_80_20": "..",
        "base_path_70_10_20": "../..",
        "insert_after": "block5e_add"
    },
    "mobilenetv2": {
        "import": "from tensorflow.keras.applications import MobileNetV2",
        "class": "MobileNetV2",
        "preprocess": "# MobileNetV2 uses its own preprocessing",
        "pooling": "'avg'",
        "base_path_80_20": "..",
        "base_path_70_10_20": "../..",
        "insert_after": "block_13_expand_relu"
    },
    "vgg16": {
        "import": "from tensorflow.keras.applications import VGG16",
        "class": "VGG16",
        "preprocess": "# VGG16 uses its own preprocessing",
        "pooling": "None",
        "extra_layer": "Flatten()",
        "base_path_80_20": "..",
        "base_path_70_10_20": "../..",
        "insert_after": "block3_pool"
    },
    "densenet201": {
        "import": "from tensorflow.keras.applications import DenseNet201",
        "class": "DenseNet201",
        "preprocess": "from tensorflow.keras.applications.densenet import preprocess_input",
        "pooling": "None",
        "base_path_80_20": "..",
        "base_path_70_10_20": "../..",
        "insert_after": "conv3_block12_concat"
    }
}

# Attention module configurations
ATTENTION_MODULES = {
    "se": {
        "name": "SE",
        "import": "from attention_modules import SEBlock",
        "class": "SEBlock",
        "params": {"reduction_ratio": 16},
        "config_name": "SE_CONFIG"
    },
    "cbam": {
        "name": "CBAM",
        "import": "from attention_modules import CBAMBlock",
        "class": "CBAMBlock",
        "params": {"reduction_ratio": 16, "spatial_kernel": 7},
        "config_name": "CBAM_CONFIG"
    },
    "eca": {
        "name": "ECA",
        "import": "from attention_modules import ECABlock",
        "class": "ECABlock",
        "params": {"kernel_size": None, "gamma": 2, "b": 1},
        "config_name": "ECA_CONFIG"
    }
}

# MHA config for reference
MHA_CONFIGS = {
    "densenet169": {"dim_red": 128, "reduction_factor": 10, "num_heads": 8, "insert_after": "conv3_block12_concat"},
    "resnet50": {"dim_red": 256, "reduction_factor": 4, "num_heads": 8, "insert_after": "conv3_block4_out"},
    "efficientnetv2s": {"dim_red": 128, "reduction_factor": 1, "num_heads": 8, "insert_after": "block5e_add"},
    "mobilenetv2": {"dim_red": 32, "reduction_factor": 3, "num_heads": 8, "insert_after": "block_13_expand_relu"},
    "vgg16": {"dim_red": 128, "reduction_factor": 4, "num_heads": 8, "insert_after": "block3_pool"},
    "densenet201": {"dim_red": 128, "reduction_factor": 4, "num_heads": 8, "insert_after": "conv3_block12_concat"},
}

SEEDS = [29, 11, 26, 29]


def generate_comparison_notebook(model_key, attention_type, split_type, run_idx, results_dir, dataset="mendeley"):
    """Generate a single comparison notebook for a specific attention module."""
    model = MODELS[model_key]
    attention = ATTENTION_MODULES[attention_type]
    seed = SEEDS[run_idx]
    
    # Determine dataset paths and class names
    if dataset == "plantvillage":
        dataset_path_suffix = "PlantVillage_Dataset"
        class_names = "['Potato___Early_blight', 'Potato___healthy', 'Potato___Late_blight']"
    else:
        dataset_path_suffix = "Mendeley_Dataset"
        class_names = "['Bacteria', 'Fungi', 'Healthy', 'Nematode', 'Pest', 'Phytopthora', 'Virus']"
    
    # Determine paths
    if split_type == "80_20":
        base_path = model["base_path_80_20"]
        split_comment = "# Stratified split (80 train / 20 validation)"
        split_code = """train_paths, val_paths, train_labels, val_labels = train_test_split(
    image_paths,
    labels,
    test_size=0.2,
    stratify=labels,
    random_state=SEED,
    shuffle=True
)"""
        val_name = "val"
        eval_gen = "val_generator"
    else:
        base_path = model["base_path_70_10_20"]
        split_comment = "# Stratified split (70 train / 10 val / 20 test)"
        split_code = """train_paths, temp_paths, train_labels, temp_labels = train_test_split(
    image_paths,
    labels,
    test_size=0.30,
    stratify=labels,
    random_state=SEED,
    shuffle=True
)

val_paths, test_paths, val_labels, test_labels = train_test_split(
    temp_paths,
    temp_labels,
    test_size=2/3,
    stratify=temp_labels,
    random_state=SEED,
    shuffle=True
)"""
        val_name = "test"
        eval_gen = "test_generator"
    
    # Build cells
    cells = []
    
    # Cell 1: Imports
    imports = [
        "import tensorflow as tf",
        "import numpy as np",
        "import random",
        "import os",
        "import json",
        "import matplotlib.pyplot as plt",
        "import seaborn as sns",
        "",
        "from sklearn.metrics import (",
        "    classification_report,",
        "    confusion_matrix,",
        "    accuracy_score,",
        "    precision_score,",
        "    recall_score,",
        "    f1_score,",
        "    matthews_corrcoef,",
        "    balanced_accuracy_score",
        ")",
        "",
        model["import"],
        "from tensorflow.keras.models import Model",
        "from tensorflow.keras.layers import Dense, GlobalAveragePooling2D",
        "from tensorflow.keras.optimizers import Adam",
        "from tensorflow.keras.callbacks import (",
        "    ReduceLROnPlateau,",
        "    EarlyStopping,",
        "    ModelCheckpoint,",
        "    CSVLogger",
        ")",
        "",
        "# Import attention module",
        "import sys",
        "sys.path.append('../../')",
        attention["import"],
    ]
    if model.get("extra_layer"):
        imports.append("from tensorflow.keras.layers import " + model["extra_layer"])
    else:
        imports.append("from tensorflow.keras.layers import Dense, GlobalAveragePooling2D")
    cells.append({
        "cell_type": "code",
        "execution_count": 1,
        "metadata": {},
        "outputs": [],
        "source": imports,
        "id": "042fe513"
    })
    
    # Cell 2: Seed
    cells.append({
        "cell_type": "code",
        "execution_count": 2,
        "metadata": {},
        "outputs": [],
        "source": [
            f"SEED = {seed}",
            "tf.random.set_seed(SEED)",
            "np.random.seed(SEED)",
            "random.seed(SEED)"
        ],
        "id": "01966f00"
    })
    
    # Cell 3: GPU config
    cells.append({
        "cell_type": "code",
        "execution_count": 3,
        "metadata": {},
        "outputs": [],
        "source": [
            "\n",
            "# Cross-platform GPU configuration for CUDA (Linux/Windows)\n",
            "import tensorflow as tf\n",
            "import os\n",
            "import platform\n",
            "\n",
            "# Suppress TensorFlow INFO/WARNING logs (optional)\n",
            "os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'\n",
            "\n",
            "# Enable GPU memory growth (cross-platform)\n",
            "gpus = tf.config.list_physical_devices('GPU')\n",
            "print(f\"OS: {platform.system()}\")\n",
            "print(f\"GPUs found: {len(gpus)}\")\n",
            "\n",
            "if gpus:\n",
            "    try:\n",
            "        for gpu in gpus:\n",
            "            tf.config.experimental.set_memory_growth(gpu, True)\n",
            "        print(\"GPU memory growth enabled\")\n",
            "    except RuntimeError as e:\n",
            "        print(f\"GPU memory growth setting skipped: {e}\")\n",
            "    \n",
            "    # Print GPU details\n",
            "    for i, gpu in enumerate(gpus):\n",
            "        print(f\"  GPU {i}: {gpu.name}\")\n",
            "else:\n",
            "    print(\"No GPU found, using CPU\")"
        ],
        "id": "4ba74430"
    })
    
    # Cell 4: TF version
    cells.append({
        "cell_type": "code",
        "execution_count": 4,
        "metadata": {},
        "outputs": [],
        "source": [
            "import tensorflow as tf\n",
            "print(f\"TensorFlow version: {tf.__version__}\")\n",
            "print(f\"Built with CUDA: {tf.test.is_built_with_cuda()}\")\n",
            "print(f\"GPU available: {tf.config.list_physical_devices('GPU')}\")\n",
            "# Check CUDA availability\n",
            "try:\n",
            "    from tensorflow.python.compiler.tensorrt import trt_convert as trt\n",
            "    print(\"TensorRT available\")\n",
            "except ImportError:\n",
            "    print(\"TensorRT not available\")"
        ],
        "id": "80f4afc9"
    })
    
    # Cell 5: Mixed precision
    cells.append({
        "cell_type": "code",
        "execution_count": 5,
        "metadata": {},
        "outputs": [],
        "source": [
            "from tensorflow.keras import mixed_precision\n",
            "import tensorflow as tf\n",
            "\n",
            "# Mixed precision policy with fallback for unsupported hardware\n",
            "gpus = tf.config.list_physical_devices('GPU')\n",
            "if gpus:\n",
            "    try:\n",
            "        # Check if GPU supports mixed precision (compute capability >= 7.0)\n",
            "        gpu_details = tf.config.experimental.get_device_details(gpus[0])\n",
            "        compute_capability = gpu_details.get('compute_capability', (0, 0))\n",
            "        if compute_capability[0] >= 7:\n",
            "            mixed_precision.set_global_policy('mixed_float16')\n",
            "            print(\"Mixed precision (float16) enabled\")\n",
            "        else:\n",
            "            mixed_precision.set_global_policy('float32')\n",
            "            print(f\"GPU compute capability {compute_capability} < 7.0, using float32\")\n",
            "    except:\n",
            "        # Fallback for older TF versions or unknown GPU\n",
            "        mixed_precision.set_global_policy('mixed_float16')\n",
            "        print(\"Mixed precision (float16) enabled (fallback)\")\n",
            "else:\n",
            "    mixed_precision.set_global_policy('float32')\n",
            "    print(\"No GPU, using float32\")\n",
            "\n",
            "policy = mixed_precision.global_policy()\n",
            "print(f\"Active policy: {policy.name}\")"
        ],
        "id": "a3233c76"
    })
    
    # Cell 6: Config
    config_lines = [
        f'IMAGE_SIZE = {BASE_CONFIG["IMAGE_SIZE"]}',
        "",
        f'BATCH_SIZE = {BASE_CONFIG["BATCH_SIZE"]}',
        "",
        f'EPOCHS = {BASE_CONFIG["EPOCHS"]}',
        "",
        f'LEARNING_RATE = {BASE_CONFIG["LEARNING_RATE"]}',
        "",
        f'DATASET_PATH = str(Path("{base_path}") / "{dataset_path_suffix}")',
        "",
        f'RESULTS_DIR = "{results_dir}"',
        "",
        "os.makedirs(RESULTS_DIR, exist_ok=True)"
    ]
    cells.append({
        "cell_type": "code",
        "execution_count": 6,
        "metadata": {},
        "outputs": [],
        "source": config_lines,
        "id": "dc095481"
    })
    
    # Cell 7-10: Commented old generators
    for i, src in enumerate([
        "# train_datagen = tf.keras.preprocessing.image.ImageDataGenerator(\n\n#     rescale=1./255,\n\n#     rotation_range=40,\n\n#     zoom_range=[0, 0.3],\n\n#     horizontal_flip=True,\n\n#     vertical_flip=True,\n\n#     validation_split=0.2\n# )",
        "# val_datagen = tf.keras.preprocessing.image.ImageDataGenerator(\n\n#     rescale=1./255,\n\n#     validation_split=0.2\n# )",
        "# train_generator = train_datagen.flow_from_directory(\n\n#     DATASET_PATH,\n\n#     target_size=IMAGE_SIZE,\n\n#     batch_size=BATCH_SIZE,\n\n#     class_mode='categorical',\n\n#     subset='training',\n\n#     shuffle=True,\n\n#     seed=SEED\n# )",
        "# val_generator = val_datagen.flow_from_directory(\n\n#     DATASET_PATH,\n\n#     target_size=IMAGE_SIZE,\n\n#     batch_size=BATCH_SIZE,\n\n#     class_mode='categorical',\n\n#     subset='validation',\n\n#     shuffle=False,\n\n#     seed=SEED\n# )\n\n# CLASS_NAMES = list(train_generator.class_indices.keys())\n\n# NUM_CLASSES = len(CLASS_NAMES)\n\n# print(\"\\nClasses:\")\n# print(CLASS_NAMES)"
    ]):
        cells.append({
            "cell_type": "code",
            "execution_count": 7 + i,
            "metadata": {},
            "outputs": [],
            "source": src.split("\n"),
            "id": str(7 + i)
        })
    
    # Cell 11: Data loading
    data_source = [
        "import os",
        "import pandas as pd",
        "import tensorflow as tf",
        "from pathlib import Path",
        "from sklearn.model_selection import train_test_split",
        "",
        "# Collect image paths and labels",
        "DATASET_PATH = Path(DATASET_PATH)",
        "",
        "image_paths = []",
        "labels = []",
        "",
        "for class_name in os.listdir(DATASET_PATH):",
        "    class_dir = DATASET_PATH / class_name",
        "",
        "    if class_dir.is_dir():",
        "        for img in class_dir.iterdir():",
        "            image_paths.append(str(img))",
        "            labels.append(class_name)",
        "",
        split_comment,
        split_code,
        "",
        "# DataFrames",
        "train_df = pd.DataFrame({",
        "    'filename': train_paths,",
        "    'class': train_labels",
        "})",
        "",
        "val_df = pd.DataFrame({",
        "    'filename': val_paths,",
        "    'class': val_labels",
        "})",
        "",
        "# SAME augmentation",
    ]
    if model.get("preprocess") and not model["preprocess"].startswith("#"):
        data_source.append(model["preprocess"])
        data_source.append("train_datagen = tf.keras.preprocessing.image.ImageDataGenerator(")
        data_source.append("    preprocessing_function=preprocess_input,")
        data_source.append("    rotation_range=40,")
        data_source.append("    zoom_range=0.3,")
        data_source.append("    horizontal_flip=True,")
        data_source.append("    vertical_flip=True")
        data_source.append(")")
        data_source.append("")
        data_source.append("val_datagen = tf.keras.preprocessing.image.ImageDataGenerator(")
        data_source.append("    preprocessing_function=preprocess_input")
        data_source.append(")")
    else:
        data_source.extend([
            "train_datagen = tf.keras.preprocessing.image.ImageDataGenerator(",
            "    rescale=1./255,",
            "    rotation_range=40,",
            "    zoom_range=0.3,",
            "    horizontal_flip=True,",
            "    vertical_flip=True",
            ")",
            "",
            "val_datagen = tf.keras.preprocessing.image.ImageDataGenerator(",
            "    rescale=1./255",
            ")"
        ])
    
    data_source.extend([
        "",
        "# Generators",
        f"train_generator = train_datagen.flow_from_dataframe(",
        f"    train_df,",
        f"    x_col='filename',",
        f"    y_col='class',",
        f"    target_size=IMAGE_SIZE,",
        f"    batch_size=BATCH_SIZE,",
        f"    class_mode='categorical',",
        f"    shuffle=True,",
        f"    seed=SEED",
        f")",
        "",
        f"val_generator = val_datagen.flow_from_dataframe(",
        f"    val_df,",
        f"    x_col='filename',",
        f"    y_col='class',",
        f"    target_size=IMAGE_SIZE,",
        f"    batch_size=BATCH_SIZE,",
        f"    class_mode='categorical',",
        f"    shuffle=False",
        f")",
        "",
        "CLASS_NAMES = list(train_generator.class_indices.keys())",
        "NUM_CLASSES = len(CLASS_NAMES)",
        "",
        "print(\"Classes:\", CLASS_NAMES)",
        f"print(\"Train samples:\", train_generator.samples)",
        f"print(\"Validation samples:\", {val_name}_generator.samples)",
        "",
        "# Expected classes:",
        f"# {class_names}"
    ])
    cells.append({
        "cell_type": "code",
        "execution_count": 11,
        "metadata": {},
        "outputs": [],
        "source": data_source,
        "id": "a814ae55"
    })
    
    # Cell 12: Base model
    pool = model["pooling"]
    cells.append({
        "cell_type": "code",
        "execution_count": 12,
        "metadata": {},
        "outputs": [],
        "source": [
            f"base_model = {model['class']}(",
            "",
            "    weights='imagenet',",
            "",
            "    include_top=False,",
            "",
            f"    input_shape=({BASE_CONFIG['IMAGE_SIZE'][0]}, {BASE_CONFIG['IMAGE_SIZE'][1]}, 3),",
            "",
            f"    pooling={pool}",
            ")"
        ],
        "id": "12f6a749"
    })
    
    # Cell 13-14: Frozen layers
    cells.append({
        "cell_type": "code",
        "execution_count": 13,
        "metadata": {},
        "outputs": [],
        "source": ["# base_model.trainable = False"],
        "id": "13"
    })
    cells.append({
        "cell_type": "code",
        "execution_count": 14,
        "metadata": {},
        "outputs": [],
        "source": [
            "# for layer in base_model.layers[:-40]:\n#     layer.trainable = False\n\n# for layer in base_model.layers[-40:]:\n#     layer.trainable = True"
        ],
        "id": "14"
    })
    
    # Cell 15: Model head with attention
    attention_config = ATTENTION_MODULES[attention_type]
    head_source = [
        f"# {attention_config['name']} Configuration",
        f"{attention_config['config_name']} = {{",
        *[f"    \"{k}\": {v}," for k, v in ATTENTION_MODULES[attention_type]["params"].items()],
        "}",
        f"INSERT_AFTER_LAYER = \"{model['insert_after']}\"",
        "",
        "# Build model with attention inserted",
        "x = base_model.input",
        "",
        "# Process layers up to insertion point",
        "inserted_attention = False",
        "for layer in base_model.layers:",
        "    x = layer(x)",
        "    ",
        "    # Insert attention after specific layer",
        "    if layer.name == INSERT_AFTER_LAYER and not inserted_attention:",
        "        print(f\"Inserting {attention_config['name']} after layer: {layer.name}\")",
        "        print(f\"  Feature map shape: {x.shape}\")",
        "        ",
        f"        attention_block = {attention_config['class']}(",
        *[f"            {k}={v}," for k, v in ATTENTION_MODULES[attention_type]["params"].items()],
        f"            name=\"{attention_type}_block_{model_key}_block3_4\"",
        "        )",
        "        x = attention_block(x)",
        "        inserted_attention = True",
        "        print(f\"  Attention output shape: {x.shape}\")",
        "",
        "if not inserted_attention:",
        "    raise ValueError(f\"Layer {INSERT_AFTER_LAYER} not found in model\")",
        "",
        "# Global average pooling after attention",
        "x = tf.keras.layers.GlobalAveragePooling2D()(x)",
        "",
        "outputs = Dense(",
        "    NUM_CLASSES,",
        "    activation='softmax',",
        "    dtype='float32'",
        ")(x)",
        "",
        "model = Model(",
        "    inputs=base_model.input,",
        "    outputs=outputs",
        ")"
    ]
    cells.append({
        "cell_type": "code",
        "execution_count": 15,
        "metadata": {},
        "outputs": [],
        "source": head_source,
        "id": "79bfacaa"
    })
    
    # Cell 16: Optimizer
    cells.append({
        "cell_type": "code",
        "execution_count": 16,
        "metadata": {},
        "outputs": [],
        "source": [
            "optimizer = Adam(",
            "    learning_rate=LEARNING_RATE",
            ")"
        ],
        "id": "2e9c979d"
    })
    
    # Cell 17: Compile
    cells.append({
        "cell_type": "code",
        "execution_count": 17,
        "metadata": {},
        "outputs": [],
        "source": [
            "model.compile(",
            "",
            "    optimizer=optimizer,",
            "",
            "    loss='categorical_crossentropy',",
            "",
            "    metrics=['accuracy']",
            ")",
            "",
            "model.summary()"
        ],
        "id": "4ec80fc2"
    })
    
    # Cell 18: Callbacks
    val_monitor = f"{val_name}_generator"
    cells.append({
        "cell_type": "code",
        "execution_count": 18,
        "metadata": {},
        "outputs": [],
        "source": [
            "reduce_lr = ReduceLROnPlateau(",
            "",
            "    monitor='val_loss',",
            "",
            "    factor=0.2,",
            "",
            "    patience=3,",
            "",
            "    verbose=1",
            ")",
            "",
            "early_stop = EarlyStopping(",
            "",
            "    monitor='val_loss',",
            "",
            "    patience=15,",
            "",
            "    min_delta=0.001,",
            "",
            "    restore_best_weights=True,",
            "",
            "    verbose=1",
            ")",
            "",
            "checkpoint = ModelCheckpoint(",
            "",
            "    filepath=os.path.join(",
            "        RESULTS_DIR,",
            "        \"best.keras\"",
            "    ),",
            "",
            "    monitor='val_loss',",
            "",
            "    save_best_only=True,",
            "",
            "    verbose=1",
            ")",
            "",
            "csv_logger = CSVLogger(",
            "",
            "    os.path.join(",
            "        RESULTS_DIR,",
            "        \"training_log.csv\"",
            "    )",
            ")"
        ],
        "id": "4ef43a5c"
    })
    
    # Cell 19: GPU print
    cells.append({
        "cell_type": "code",
        "execution_count": 19,
        "metadata": {},
        "outputs": [],
        "source": [
            "import tensorflow as tf\n",
            "\n",
            "print(tf.config.list_physical_devices('GPU'))"
        ],
        "id": "c2119ccb"
    })
    
    # Cell 20: Fit
    fit_source = [
        "history = model.fit(",
        "",
        f"    train_generator,",
        f"    validation_data={val_monitor},",
        "",
        "    epochs=EPOCHS,",
        "",
        "    callbacks=[",
        "        reduce_lr,",
        "        early_stop,",
        "        checkpoint,",
        "        csv_logger",
        "    ]",
        ")"
    ]
    cells.append({
        "cell_type": "code",
        "execution_count": 20,
        "metadata": {},
        "outputs": [],
        "source": fit_source,
        "id": "e987afb1"
    })
    
    # Cell 21: Save model
    cells.append({
        "cell_type": "code",
        "execution_count": 21,
        "metadata": {},
        "outputs": [],
        "source": [
            "model.save(",
            "    os.path.join(",
            "        RESULTS_DIR,",
            "        \"final.keras\"",
            "    )",
            ")"
        ],
        "id": "f94a1397"
    })
    
    # Cells 22-35: Standard evaluation and plotting (same as before)
    standard_cells = [
        # 22: Loss curve
        {
            "cell_type": "code",
            "execution_count": 22,
            "metadata": {},
            "outputs": [],
            "source": [
                "plt.figure(figsize=(10, 6))",
                "",
                "plt.plot(",
                "    history.history['loss'],",
                "    label='Train Loss'",
                ")",
                "",
                "plt.plot(",
                "    history.history['val_loss'],",
                "    label='Validation Loss'",
                ")",
                "",
                "plt.xlabel(\"Epoch\")",
                "plt.ylabel(\"Loss\")",
                "plt.title(\"Training vs Validation Loss\")",
                "plt.legend()",
                "",
                "plt.savefig(",
                "    os.path.join(",
                "        RESULTS_DIR,",
                "        \"loss_curve.png\"",
                "    )",
                ")"
            ],
            "id": "8d92d5d3"
        },
        # 23: Close
        {
            "cell_type": "code",
            "execution_count": 23,
            "metadata": {},
            "outputs": [],
            "source": ["plt.close()"],
            "id": "78816f1e"
        },
        # 24: Accuracy curve
        {
            "cell_type": "code",
            "execution_count": 24,
            "metadata": {},
            "outputs": [],
            "source": [
                "plt.figure(figsize=(10, 6))",
                "",
                "plt.plot(",
                "    history.history['accuracy'],",
                "    label='Train Accuracy'",
                ")",
                "",
                "plt.plot(",
                "    history.history['val_accuracy'],",
                "    label='Validation Accuracy'",
                ")",
                "",
                "plt.xlabel(\"Epoch\")",
                "plt.ylabel(\"Accuracy\")",
                "plt.title(\"Training vs Validation Accuracy\")",
                "plt.legend()",
                "",
                "plt.savefig(",
                "    os.path.join(",
                "        RESULTS_DIR,",
                "        \"accuracy_curve.png\"",
                "    )",
                ")"
            ],
            "id": "896a028b"
        },
        # 25: Close
        {
            "cell_type": "code",
            "execution_count": 25,
            "metadata": {},
            "outputs": [],
            "source": ["\n", "plt.close()"],
            "id": "a7342f89"
        },
        # 26: Evaluate
        {
            "cell_type": "code",
            "execution_count": 26,
            "metadata": {},
            "outputs": [],
            "source": [
                "print(\"\\nEvaluating Model...\\n\")",
                "",
                f"{eval_gen}.reset()",
                "",
                "predictions = model.predict(eval_gen)",
                "",
                "y_pred = np.argmax(predictions, axis=1)",
                "",
                f"y_true = {eval_gen}.classes"
            ],
            "id": "adbeca4b"
        },
        # 27: Metrics calc
        {
            "cell_type": "code",
            "execution_count": 27,
            "metadata": {},
            "outputs": [],
            "source": [
                "accuracy = accuracy_score(y_true, y_pred)",
                "",
                "precision = precision_score(",
                "    y_true,",
                "    y_pred,",
                "    average='weighted'",
                ")",
                "",
                "recall = recall_score(",
                "    y_true,",
                "    y_pred,",
                "    average='weighted'",
                ")",
                "",
                "f1 = f1_score(",
                "    y_true,",
                "    y_pred,",
                "    average='weighted'",
                ")",
                "",
                "mcc = matthews_corrcoef(",
                "    y_true,",
                "    y_pred",
                ")",
                "",
                "balanced_acc = balanced_accuracy_score(",
                "    y_true,",
                "    y_pred",
                ")"
            ],
            "id": "42f93aea"
        },
        # 28: Print metrics
        {
            "cell_type": "code",
            "execution_count": 28,
            "metadata": {},
            "outputs": [],
            "source": [
                "print(\"=\" * 50)",
                "",
                "print(f\"Accuracy           : {accuracy*100:.2f}%\")",
                "",
                "print(f\"Precision          : {precision*100:.2f}%\")",
                "",
                "print(f\"Recall             : {recall*100:.2f}%\")",
                "",
                "print(f\"F1-Score           : {f1*100:.2f}%\")",
                "",
                "print(f\"MCC                : {mcc:.4f}\")",
                "",
                "print(f\"Balanced Accuracy  : {balanced_acc*100:.2f}%\")",
                "",
                "print(\"=\" * 50)"
            ],
            "id": "f0035c93"
        },
        # 29: Save metrics.json
        {
            "cell_type": "code",
            "execution_count": 29,
            "metadata": {},
            "outputs": [],
            "source": [
                "metrics = {",
                "",
                "    \"accuracy\": float(accuracy),",
                "",
                "    \"precision\": float(precision),",
                "",
                "    \"recall\": float(recall),",
                "",
                "    \"f1_score\": float(f1),",
                "",
                "    \"mcc\": float(mcc),",
                "",
                "    \"balanced_accuracy\": float(balanced_acc)",
                "}",
                "",
                "with open(",
                "    os.path.join(",
                "        RESULTS_DIR,",
                "        \"metrics.json\"",
                "    ),",
                "    \"w\"",
                ") as f:",
                "",
                "    json.dump(",
                "        metrics,",
                "        f,",
                "        indent=4",
                "    )"
            ],
            "id": "44a2a470"
        },
        # 30: Classification report
        {
            "cell_type": "code",
            "execution_count": 30,
            "metadata": {},
            "outputs": [],
            "source": [
                "report = classification_report(",
                "",
                "    y_true,",
                "",
                "    y_pred,",
                "",
                "    target_names=CLASS_NAMES,",
                "",
                "    digits=4",
                ")",
                "",
                "print(\"\\nClassification Report:\\n\")",
                "print(report)",
                "",
                "with open(",
                "    os.path.join(",
                "        RESULTS_DIR,",
                "        \"classification_report.txt\"",
                "    ),",
                "    \"w\"",
                ") as f:",
                "",
                "    f.write(report)"
            ],
            "id": "42ec17ed"
        },
        # 31: Confusion matrix
        {
            "cell_type": "code",
            "execution_count": 31,
            "metadata": {},
            "outputs": [],
            "source": [
                "cm = confusion_matrix(y_true, y_pred)",
                "",
                "plt.figure(figsize=(12, 10))",
                "",
                "sns.heatmap(",
                "    cm,",
                "    annot=True,",
                "    fmt='d',",
                "    cmap='Blues',",
                "    xticklabels=CLASS_NAMES,",
                "    yticklabels=CLASS_NAMES",
                ")",
                "plt.xlabel(\"Predicted\")",
                "plt.ylabel(\"Actual\")",
                "plt.title(\"Confusion Matrix\")",
                "",
                "plt.savefig(",
                "    os.path.join(",
                "        RESULTS_DIR,",
                "        \"confusion_matrix.png\"",
                "    )",
                ")",
                "",
                "plt.close()"
            ],
            "id": "e1f3b5c6"
        },
        # 32: History.json
        {
            "cell_type": "code",
            "execution_count": 32,
            "metadata": {},
            "outputs": [],
            "source": [
                "with open(",
                "    os.path.join(",
                "        RESULTS_DIR,",
                "        \"history.json\"",
                "    ),",
                "    \"w\"",
                ") as f:",
                "",
                "    json.dump(",
                "        history.history,",
                "        f,",
                "        indent=4",
                "    )"
            ],
            "id": "h8g7f6e5"
        },
        # 33: Final save
        {
            "cell_type": "code",
            "execution_count": 33,
            "metadata": {},
            "outputs": [],
            "source": [
                "history_dict = history.history",
                "",
                "with open(",
                "    os.path.join(",
                "        RESULTS_DIR,",
                "        \"history.json\"",
                "    ),",
                "    \"w\"",
                ") as f:",
                "",
                "    json.dump(",
                "        history_dict,",
                "        f,",
                "        indent=4",
                "    )",
                "",
                "print(\"\\nEverything saved in /results directory\")",
                "",
                "print(\"\\nSaved Files:\")",
                "",
                "for file in os.listdir(RESULTS_DIR):",
                "    print(\" -\", file)"
            ],
            "id": "i9j8k7l6"
        },
        # 34: Overlap check
        {
            "cell_type": "code",
            "execution_count": 34,
            "metadata": {},
            "outputs": [],
            "source": [
                "train_set = set(train_paths)",
                "val_set = set(val_paths)",
                "test_set = set(test_paths)" if split_type == "70_10_20" else "",
                "",
                "print(\"Overlap:\", len(train_set & val_set))",
                "print(\"Overlap:\", len(train_set & test_set))" if split_type == "70_10_20" else "",
                "print(\"Overlap:\", len(val_set & test_set))" if split_type == "70_10_20" else ""
            ],
            "id": "a06ca176"
        },
        # 35: Class distributions
        {
            "cell_type": "code",
            "execution_count": 35,
            "metadata": {},
            "outputs": [],
            "source": [
                "train_df['class'].value_counts()",
                f"{val_name}_df['class'].value_counts()",
                "test_df['class'].value_counts()" if split_type == "70_10_20" else ""
            ],
            "id": "96d07b5f"
        }
    ]
    cells.extend(standard_cells)
    
    # Build notebook
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "name": "python",
                "version": "3.10.12"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 5
    }
    return notebook


def write_notebook(notebook, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(notebook, f, indent=2)
    print(f"Created: {path}")


if __name__ == "__main__":
    print("Generating comparison notebooks...")
    
    PROJECT_ROOT = Path(__file__).parent.resolve()
    BASE_OUTPUT = PROJECT_ROOT / "attention_comparison"
    
    # Generate for each model and attention type
    for model_key in ["densenet169", "resnet50", "densenet201", "efficientnetv2s", "mobilenetv2", "vgg16"]:
        for attention_type in ["se", "cbam", "eca"]:
            # 80/20 split, 4 runs
            for run_idx in range(4):
                results_dir = f"results_{run_idx + 1}"
                nb = generate_comparison_notebook(
                    model_key, attention_type, "80_20", run_idx, f"results_{run_idx + 1}", "mendeley"
                )
                out_path = BASE_OUTPUT / f"{model_key}_Mendeley_{attention_type}" / f"{model_key}_mendeley_{attention_type}_{run_idx + 1}.ipynb"
                write_notebook(nb, str(out_path))
    
    print("\nAll comparison notebooks generated!")