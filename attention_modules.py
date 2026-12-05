"""
Attention Modules for CNN Enhancement

This module provides implementations of existing plug-and-play attention modules
for comparison with our MHA module:

1. SE (Squeeze-and-Excitation) - CVPR 2018
2. CBAM (Convolutional Block Attention Module) - ECCV 2018
3. ECA (Efficient Channel Attention) - CVPR 2020

All modules are implemented as Keras Layers for easy integration.
"""

import tensorflow as tf
from tensorflow.keras.layers import Layer, Dense, GlobalAveragePooling2D, Reshape, Multiply, Conv2D, Add, Activation, Concatenate, Lambda
from tensorflow.keras import backend as K
import os

# Suppress TF logs
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'


class SEBlock(Layer):
    """
    Squeeze-and-Excitation Block (SE) - CVPR 2018
    
    Paper: "Squeeze-and-Excitation Networks" - Hu et al.
    
    Channel attention mechanism that:
    1. Squeezes spatial dimensions via Global Average Pooling
    2. Excites channels via two FC layers with bottleneck
    3. Recalibrates channel-wise feature responses
    
    Args:
        reduction_ratio: Channel reduction ratio (default: 16)
    """
    
    def __init__(self, reduction_ratio=16, name="se_block", **kwargs):
        super().__init__(name=name, **kwargs)
        self.reduction_ratio = reduction_ratio
        
    def build(self, input_shape):
        self.channels = input_shape[-1]
        self.reduced_channels = max(self.channels // self.reduction_ratio, 1)
        
        # Squeeze: Global Average Pooling
        self.global_pool = GlobalAveragePooling2D(name=f"{self.name}_gap")
        
        # Excitation: Two FC layers
        self.fc1 = Dense(
            self.reduced_channels,
            activation='relu',
            use_bias=False,
            name=f"{self.name}_fc1"
        )
        self.fc2 = Dense(
            self.channels,
            activation='sigmoid',
            use_bias=False,
            name=f"{self.name}_fc2"
        )
        
        # Reshape for broadcasting
        self.reshape = Reshape((1, 1, self.channels), name=f"{self.name}_reshape")
        
        # Channel-wise multiplication
        self.multiply = Multiply(name=f"{self.name}_multiply")
        
        super().build(input_shape)
    
    def call(self, inputs):
        # Squeeze
        x = self.global_pool(inputs)  # (batch, channels)
        
        # Excitation
        x = self.fc1(x)  # (batch, reduced_channels)
        x = self.fc2(x)  # (batch, channels)
        
        # Reshape for broadcasting
        x = self.reshape(x)  # (batch, 1, 1, channels)
        
        # Scale
        output = self.multiply([inputs, x])
        
        return output
    
    def get_config(self):
        config = super().get_config()
        config.update({"reduction_ratio": self.reduction_ratio})
        return config


class SpatialAttention(Layer):
    """Spatial Attention Module for CBAM"""
    
    def __init__(self, kernel_size=7, name="spatial_attention", **kwargs):
        super().__init__(name=name, **kwargs)
        self.kernel_size = kernel_size
        
    def build(self, input_shape):
        self.conv = Conv2D(
            filters=1,
            kernel_size=self.kernel_size,
            padding='same',
            activation='sigmoid',
            use_bias=False,
            name=f"{self.name}_conv"
        )
        super().build(input_shape)
    
    def call(self, inputs):
        # Channel-wise average and max pooling
        avg_pool = tf.reduce_mean(inputs, axis=-1, keepdims=True)
        max_pool = tf.reduce_max(inputs, axis=-1, keepdims=True)
        
        # Concatenate and convolve
        x = tf.concat([avg_pool, max_pool], axis=-1)
        attention_map = self.conv(x)
        
        return attention_map
    
    def get_config(self):
        config = super().get_config()
        config.update({"kernel_size": self.kernel_size})
        return config


class ChannelAttention(Layer):
    """Channel Attention Module for CBAM"""
    
    def __init__(self, reduction_ratio=16, name="channel_attention", **kwargs):
        super().__init__(name=name, **kwargs)
        self.reduction_ratio = reduction_ratio
        
    def build(self, input_shape):
        self.channels = input_shape[-1]
        self.reduced_channels = max(self.channels // self.reduction_ratio, 1)
        
        # Shared MLP
        self.mlp = tf.keras.Sequential([
            Dense(self.reduced_channels, activation='relu', use_bias=False, name=f"{self.name}_fc1"),
            Dense(self.channels, use_bias=False, name=f"{self.name}_fc2")
        ], name=f"{self.name}_mlp")
        
        super().build(input_shape)
    
    def call(self, inputs):
        # Average pooling path
        avg_pool = tf.reduce_mean(inputs, axis=[1, 2], keepdims=True)
        avg_out = self.mlp(avg_pool)
        
        # Max pooling path
        max_pool = tf.reduce_max(inputs, axis=[1, 2], keepdims=True)
        max_out = self.mlp(max_pool)
        
        # Combine
        attention = tf.nn.sigmoid(avg_out + max_out)
        return attention
    
    def get_config(self):
        config = super().get_config()
        config.update({"reduction_ratio": self.reduction_ratio})
        return config


class CBAMBlock(Layer):
    """
    Convolutional Block Attention Module (CBAM) - ECCV 2018
    
    Paper: "CBAM: Convolutional Block Attention Module" - Woo et al.
    
    Combines channel and spatial attention sequentially:
    1. Channel Attention: "What" is meaningful
    2. Spatial Attention: "Where" is informative
    
    Args:
        reduction_ratio: Channel reduction ratio for channel attention
        spatial_kernel: Kernel size for spatial attention
    """
    
    def __init__(self, reduction_ratio=16, spatial_kernel=7, name="cbam_block", **kwargs):
        super().__init__(name=name, **kwargs)
        self.reduction_ratio = reduction_ratio
        self.spatial_kernel = spatial_kernel
        
    def build(self, input_shape):
        self.channel_attention = ChannelAttention(
            reduction_ratio=self.reduction_ratio,
            name=f"{self.name}_channel"
        )
        self.spatial_attention = SpatialAttention(
            kernel_size=self.spatial_kernel,
            name=f"{self.name}_spatial"
        )
        self.multiply1 = Multiply(name=f"{self.name}_mul1")
        self.multiply2 = Multiply(name=f"{self.name}_mul2")
        super().build(input_shape)
    
    def call(self, inputs):
        # Channel attention
        channel_att = self.channel_attention(inputs)
        x = self.multiply1([inputs, channel_att])
        
        # Spatial attention
        spatial_att = self.spatial_attention(x)
        output = self.multiply2([x, spatial_att])
        
        return output
    
    def get_config(self):
        config = super().get_config()
        config.update({
            "reduction_ratio": self.reduction_ratio,
            "spatial_kernel": self.spatial_kernel
        })
        return config


class ECABlock(Layer):
    """
    Efficient Channel Attention (ECA) - CVPR 2020
    
    Paper: "ECA-Net: Efficient Channel Attention for Deep Convolutional Neural Networks" - Wang et al.
    
    Efficient channel attention without dimensionality reduction:
    1. Global Average Pooling
    2. 1D Convolution with adaptive kernel size
    3. Sigmoid activation
    
    Args:
        kernel_size: Kernel size for 1D convolution (adaptive if None)
        gamma: Parameter for adaptive kernel size calculation
        b: Parameter for adaptive kernel size calculation
    """
    
    def __init__(self, kernel_size=None, gamma=2, b=1, name="eca_block", **kwargs):
        super().__init__(name=name, **kwargs)
        self.kernel_size = kernel_size
        self.gamma = gamma
        self.b = b
        
    def build(self, input_shape):
        self.channels = input_shape[-1]
        
        # Adaptive kernel size if not specified
        if self.kernel_size is None:
            # Adaptive kernel size: k = |log2(C)/gamma + b/gamma|_odd
            import math
            k = int(abs((math.log2(self.channels) + self.b) / self.gamma))
            if k % 2 == 0:
                k += 1
            self.kernel_size = max(k, 3)
        else:
            self.kernel_size = self.kernel_size
        
        # 1D Convolution
        self.conv1d = Conv2D(
            filters=1,
            kernel_size=(self.kernel_size, 1),
            padding='same',
            use_bias=False,
            name=f"{self.name}_conv1d"
        )
        
        # Global Average Pooling
        self.gap = GlobalAveragePooling2D()
        
        # Reshape for 1D conv
        self.reshape1 = Reshape((1, self.channels, 1))
        self.reshape2 = Reshape((1, 1, self.channels))
        
        super().build(input_shape)
    
    def call(self, inputs):
        # Global average pooling
        x = self.gap(inputs)  # (batch, channels)
        x = self.reshape1(x)  # (batch, 1, channels, 1)
        
        # 1D convolution
        x = self.conv1d(x)  # (batch, 1, channels, 1)
        x = self.reshape2(x)  # (batch, 1, 1, channels)
        
        # Sigmoid
        attention = tf.nn.sigmoid(x)
        
        # Scale
        output = inputs * attention
        
        return output
    
    def get_config(self):
        config = super().get_config()
        config.update({
            "kernel_size": self.kernel_size,
            "gamma": self.gamma,
            "b": self.b
        })
        return config


# Configuration presets for each model
ATTENTION_CONFIGS = {
    "se": {
        "class": SEBlock,
        "params": {"reduction_ratio": 16}
    },
    "cbam": {
        "class": CBAMBlock,
        "params": {"reduction_ratio": 16, "spatial_kernel": 7}
    },
    "eca": {
        "class": ECABlock,
        "params": {"kernel_size": None, "gamma": 2, "b": 1}
    }
}


def get_attention_module(module_type, **kwargs):
    """Factory function to create attention module by type."""
    if module_type not in ATTENTION_CONFIGS:
        raise ValueError(f"Unknown attention module: {module_type}. Available: {list(ATTENTION_CONFIGS.keys())}")
    
    config = ATTENTION_CONFIGS[module_type]
    params = {**config["params"], **kwargs}
    return config["class"](**params)


def insert_attention_block(model, insert_after_layer_name, attention_module, new_model_name=None):
    """
    Insert an attention block after a specific layer in a pre-trained model.
    
    Args:
        model: Base Keras model
        insert_after_layer_name: Name of layer after which to insert attention
        attention_module: Attention module instance
        new_model_name: Name for the new model
        
    Returns:
        New model with attention block inserted
    """
    # Find the layer index
    layer_names = [layer.name for layer in model.layers]
    try:
        insert_idx = layer_names.index(insert_after_layer_name)
    except ValueError:
        raise ValueError(f"Layer '{insert_after_layer_name}' not found. Available layers: {layer_names}")
    
    # Build new model up to insertion point
    x = model.input
    for i, layer in enumerate(model.layers):
        if i <= insert_idx:
            x = layer(x)
        else:
            break
    
    # Insert attention block
    x = attention_module(x)
    
    # Continue with remaining layers
    for i, layer in enumerate(model.layers):
        if i > insert_idx:
            x = layer(x)
    
    new_model = tf.keras.Model(inputs=model.input, outputs=x, name=new_model_name or f"{model.name}_with_{attention_module.name}")
    return new_model


# Layer insertion points for each model
INSERTION_POINTS = {
    "densenet169": "conv3_block12_concat",
    "resnet50": "conv3_block4_out",
    "efficientnetv2s": "block5e_add",
    "mobilenetv2": "block_13_expand_relu",
    "vgg16": "block3_pool",
    "densenet201": "conv3_block12_concat"
}


if __name__ == "__main__":
    # Test all attention modules
    print("Testing Attention Modules...")
    
    import tensorflow as tf
    
    test_configs = [
        ("SE", SEBlock(reduction_ratio=16), (2, 14, 14, 512)),
        ("CBAM", CBAMBlock(reduction_ratio=16), (2, 14, 14, 512)),
        ("ECA", ECABlock(), (2, 14, 14, 512)),
    ]
    
    for name, module, shape in test_configs:
        dummy_input = tf.random.normal(shape)
        output = module(dummy_input)
        print(f"{name}: Input {dummy_input.shape} -> Output {output.shape} (params: {module.count_params()})")
    
    print("\nAll attention modules tested successfully!")