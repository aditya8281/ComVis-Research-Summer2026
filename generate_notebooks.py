"""
Generate all required notebooks programmatically.
This avoids manual copy-paste and ensures consistency.
Cross-platform compatible: Linux, macOS, Windows (with CUDA support).
Run with: python generate_notebooks.py
"""

import json
import os
import platform
import sys
from pathlib import Path

# Base configuration
BASE_CONFIG = {
    "SEED": 29,
    "BATCH_SIZE": 32,
    "EPOCHS": 100,
    "LEARNING_RATE": 0.0001,
    "IMAGE_SIZE": [224, 224],
}

# Model configurations
MODELS = {
    "densenet169": {
        "import": "from tensorflow.keras.applications import DenseNet169",
        "class": "DenseNet169",
        "preprocess": "from tensorflow.keras.applications.densenet import preprocess_input",
        "pooling": "None",
        "base_path_80_20": "..",
        "base_path_70_10_20": "../..",
    },
    "resnet50": {
        "import": "from tensorflow.keras.applications import ResNet50",
        "class": "ResNet50",
        "preprocess": "from tensorflow.keras.applications.resnet import preprocess_input",
        "pooling": "None",
        "base_path_80_20": "..",
        "base_path_70_10_20": "../..",
    },
    "densenet201": {
        "import": "from tensorflow.keras.applications import DenseNet201",
        "class": "DenseNet201",
        "preprocess": "from tensorflow.keras.applications.densenet import preprocess_input",
        "pooling": "None",
        "base_path_80_20": "..",
        "base_path_70_10_20": "../..",
    },
    "efficientnetv2s": {
        "import": "from tensorflow.keras.applications import EfficientNetV2S",
        "class": "EfficientNetV2S",
        "preprocess": "from tensorflow.keras.applications.efficientnet import preprocess_input",
        "pooling": "'avg'",
        "base_path_80_20": "..",
        "base_path_70_10_20": "../..",
    },
    "mobilenetv2": {
        "import": "from tensorflow.keras.applications import MobileNetV2",
        "class": "MobileNetV2",
        "preprocess": "# MobileNetV2 uses its own preprocessing",
        "pooling": "'avg'",
        "base_path_80_20": "..",
        "base_path_70_10_20": "../..",
    },
    "vgg16": {
        "import": "from tensorflow.keras.applications import VGG16",
        "class": "VGG16",
        "preprocess": "# VGG16 uses its own preprocessing",
        "pooling": "None",
        "extra_layer": "Flatten()",
        "base_path_80_20": "..",
        "base_path_70_10_20": "../..",
    },
}

# Seeds for 4 runs
SEEDS = [29, 11, 26, 29]

# MHA Configurations per model (matching your research)
MHA_CONFIGS = {
    "densenet169": {"dim_red": 128, "reduction_factor": 10, "num_heads": 8, "insert_after": "conv3_block12_concat"},
    "resnet50": {"dim_red": 256, "reduction_factor": 4, "num_heads": 8, "insert_after": "conv3_block4_out"},
    "efficientnetv2s": {"dim_red": 128, "reduction_factor": 1, "num_heads": 8, "insert_after": "block5e_add"},
    "mobilenetv2": {"dim_red": 32, "reduction_factor": 3, "num_heads": 8, "insert_after": "block_13_expand_relu"},
    "vgg16": {"dim_red": 128, "reduction_factor": 4, "num_heads": 8, "insert_after": "block3_pool"},
    "densenet201": {"dim_red": 128, "reduction_factor": 4, "num_heads": 8, "insert_after": "conv3_block12_concat"},
}

def generate_notebook(model_key, split_type, run_idx, results_dir, is_mha=False, dataset="mendeley", freeze_backbone=False):
    """Generate a single notebook."""
    model = MODELS[model_key]
    seed = SEEDS[run_idx]
    
    # Get MHA config if needed
    mha_config = MHA_CONFIGS.get(model_key, {"dim_red": 128, "reduction_factor": 4, "num_heads": 8, "insert_after": "conv3_block12_concat"})
    
    # Determine dataset paths and class names
    if dataset == "plantvillage":
        dataset_path_suffix = "PlantVillage_Dataset"
        class_names = "['Potato___Early_blight', 'Potato___healthy', 'Potato___Late_blight']"
    else:  # mendeley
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
    else:  # 70_10_20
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
    ]
    if model.get("extra_layer"):
        imports.append("from tensorflow.keras.layers import Dense, " + model["extra_layer"])
    else:
        imports.append("from tensorflow.keras.layers import Dense, GlobalAveragePooling2D")
    imports.extend([
        "from tensorflow.keras.optimizers import Adam",
        "from tensorflow.keras.callbacks import (",
        "    ReduceLROnPlateau,",
        "    EarlyStopping,",
        "    ModelCheckpoint,",
        "    CSVLogger",
        ")",
    ])
    if is_mha:
        imports.extend([
            "import sys",
            "",
            "# Import MHA module",
            "sys.path.append('../../')",
            "from mha_module import MultiHeadAttentionBlock",
        ])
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
    
    # Cell 3: GPU config (cross-platform: Linux, Windows, macOS with CUDA)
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
    
    # Cell 5: Mixed precision (with fallback for unsupported GPUs)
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
            "id": f"{7+i}"
        })
    
    # Cell 11: Data loading and split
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
    
    # Cell 13-14: Frozen layers comments (or freeze backbone for final-layer-only)
    if freeze_backbone:
        freeze_source = [
            "# Freeze backbone - only train final layer",
            "base_model.trainable = False",
            "",
            "# Unfreeze last few layers if needed (adjust as needed)",
            "# for layer in base_model.layers[-10:]:\n#     layer.trainable = True"
        ]
        for i, src in enumerate(freeze_source):
            cells.append({
                "cell_type": "code",
                "execution_count": 13 + i,
                "metadata": {},
                "outputs": [],
                "source": src.split("\n"),
                "id": f"{13+i}"
            })
    else:
        freeze_source = [
            "# base_model.trainable = False",
            "# for layer in base_model.layers[:-40]:\n#     layer.trainable = False\n\n# for layer in base_model.layers[-40:]:\n#     layer.trainable = True"
        ]
        for i, src in enumerate(freeze_source):
            cells.append({
                "cell_type": "code",
                "execution_count": 13 + i,
                "metadata": {},
                "outputs": [],
                "source": src.split("\n"),
                "id": f"{13+i}"
            })
    
    # Cell 15: Model head
    if is_mha:
        head_source = [
            "# MHA Configuration",
            f"MHA_CONFIG = {{",
            f"    \"dim_red\": {mha_config['dim_red']},",
            f"    \"reduction_factor\": {mha_config['reduction_factor']},",
            f"    \"num_heads\": {mha_config['num_heads']},",
            f"    \"dropout_rate\": 0.0",
            f"}}",
            f"INSERT_AFTER_LAYER = \"{mha_config['insert_after']}\"",
            "",
            "# Build model with MHA inserted",
            "x = base_model.input",
            "",
            "# Process layers up to insertion point",
            "inserted_mha = False",
            "for layer in base_model.layers:",
            "    x = layer(x)",
            "    ",
            "    # Insert MHA after specific layer",
            "    if layer.name == INSERT_AFTER_LAYER and not inserted_mha:",
            "        print(f\"Inserting MHA after layer: {layer.name}\")",
            "        print(f\"  Feature map shape: {x.shape}\")",
            "        ",
            "        mha_block = MultiHeadAttentionBlock(",
            "            dim_red=MHA_CONFIG['dim_red'],",
            "            reduction_factor=MHA_CONFIG['reduction_factor'],",
            "            num_heads=MHA_CONFIG['num_heads'],",
            "            dropout_rate=MHA_CONFIG['dropout_rate'],",
            f"            name=\"mha_block_{model_key}_block3_4\"",
            "        )",
            "        x = mha_block(x)",
            "        inserted_mha = True",
            "        print(f\"  MHA output shape: {x.shape}\")",
            "",
            "if not inserted_mha:",
            "    raise ValueError(f\"Layer {INSERT_AFTER_LAYER} not found in model\")",
            "",
            "# Global average pooling after MHA",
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
    else:
        if model.get("extra_layer"):
            head_source = [
                "x = base_model.output",
                f"x = {model['extra_layer']}(x)",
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
        else:
            head_source = [
                "x = base_model.output",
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
    
    # Cells 22-35: Plotting, evaluation, metrics, etc. (standard)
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
                "print(f\"F1 Score           : {f1*100:.2f}%\")",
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
                "print(f\"\\nEverything saved in {RESULTS_DIR} directory\")",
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
    print("Generating notebooks...")
    
    # Get project root directory (cross-platform)
    PROJECT_ROOT = Path(__file__).parent.resolve()
    
    # ============================================================
    # ORIGINAL MODELS - Mendeley Dataset (80/20 split, 4 runs each)
    # ============================================================
    for model_key in ["densenet169", "resnet50", "densenet201", "efficientnetv2s", "mobilenetv2", "vgg16"]:
        for run_idx in range(4):
            results_dir = f"results_{run_idx + 1}"
            nb = generate_notebook(model_key, "80_20", run_idx, results_dir, is_mha=False, dataset="mendeley")
            out_path = PROJECT_ROOT / f"{model_key}_Mendeley" / f"{model_key}_mendeley_{run_idx + 1}.ipynb"
            write_notebook(nb, str(out_path))
    
    # ============================================================
    # ORIGINAL MODELS - PlantVillage Dataset (80/20 split, 4 runs each)
    # ============================================================
    for model_key in ["densenet169", "resnet50", "densenet201"]:
        for run_idx in range(4):
            results_dir = f"results_{run_idx + 1}"
            nb = generate_notebook(model_key, "80_20", run_idx, results_dir, is_mha=False, dataset="plantvillage")
            out_path = PROJECT_ROOT / f"{model_key}_PlantVillage" / f"{model_key}_plantvillage_{run_idx + 1}.ipynb"
            write_notebook(nb, str(out_path))
    
    # ============================================================
    # DENSENET169 ONLY FINAL LAYER - Mendeley (80/20 split, 4 runs)
    # ============================================================
    for run_idx in range(4):
        results_dir = f"results_{run_idx + 1}"
        nb = generate_notebook("densenet169", "80_20", run_idx, results_dir, is_mha=False, dataset="mendeley", freeze_backbone=True)
        out_path = PROJECT_ROOT / "densenet169_Mendeley(only final layer)" / f"densenet169_mendeley_{run_idx + 1}.ipynb"
        write_notebook(nb, str(out_path))
    
    # ============================================================
    # SPLIT_STRATEGY_70_20_10 - 70/20/10 split (1 run each)
    # ============================================================
    for model_key in ["densenet169", "resnet50", "densenet201", "efficientnetv2s", "mobilenetv2", "vgg16"]:
        results_dir = "results_1"
        nb = generate_notebook(model_key, "70_10_20", 0, results_dir, is_mha=False, dataset="mendeley")
        out_path = PROJECT_ROOT / "split_strategy_70_20_10" / f"{model_key}_Mendeley" / f"{model_key}_mendeley_1.ipynb"
        write_notebook(nb, str(out_path))
    
    for model_key in ["densenet169", "resnet50", "densenet201"]:
        results_dir = "results_1"
        nb = generate_notebook(model_key, "70_10_20", 0, results_dir, is_mha=False, dataset="plantvillage")
        out_path = PROJECT_ROOT / "split_strategy_70_20_10" / f"{model_key}_PlantVillage" / f"{model_key}_PlantVillage_1.ipynb"
        write_notebook(nb, str(out_path))
    
    # ============================================================
    # MHA VERSIONS - 80/20 split (4 runs each)
    # ============================================================
    for model_key in ["densenet169", "resnet50", "densenet201", "efficientnetv2s", "mobilenetv2", "vgg16"]:
        for run_idx in range(4):
            results_dir = f"results_{run_idx + 1}"
            nb = generate_notebook(model_key, "80_20", run_idx, results_dir, is_mha=True, dataset="mendeley")
            out_path = PROJECT_ROOT / f"{model_key}_Mendeley_mha" / f"{model_key}_mendeley_mha_{run_idx + 1}.ipynb"
            write_notebook(nb, str(out_path))
    
    # ============================================================
    # MHA VERSIONS - 70/10/20 in split_strategy_70_20_10 (1 run each)
    # ============================================================
    for model_key in ["densenet169", "resnet50", "densenet201", "efficientnetv2s", "mobilenetv2", "vgg16"]:
        results_dir = "results_1"
        nb = generate_notebook(model_key, "70_10_20", 0, results_dir, is_mha=True, dataset="mendeley")
        out_path = PROJECT_ROOT / "split_strategy_70_20_10" / f"{model_key}_Mendeley_mha" / f"{model_key}_mendeley_mha_1.ipynb"
        write_notebook(nb, str(out_path))
    
    print("\nAll notebooks generated!")