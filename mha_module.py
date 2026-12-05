"""
Multi-Head Attention (MHA) Plug-and-Play Module for CNN Backbones

This module provides a reusable MHA layer that can be inserted between
CNN blocks to enhance feature representation with minimal parameter overhead.

Cross-platform compatible: Linux, macOS, Windows (with CUDA support).

Based on the research configuration:
- DenseNet169: between block 3 and 4, dim_red=128, reduction_factor=10, heads=8
- ResNet50: between block 3 and 4, dim_red=256, reduction_factor=4, heads=8
- EfficientNetV2-S: between block 3 and 4, dim_red=128, reduction_factor=1, heads=8
- MobileNetV2: between block 3 and 4, dim_red=32, reduction_factor=3, heads=8
- VGG16: between block 3 and 4, dim_red=128, reduction_factor=4, heads=8
"""

import tensorflow as tf
from tensorflow.keras.layers import Layer, Dense, Reshape, GlobalAveragePooling2D, multiply, Add, LayerNormalization
from tensorflow.keras import backend as K
import os

# Suppress TF logs for cleaner output (optional)
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'


class MultiHeadAttentionBlock(Layer):
    """
    Multi-Head Attention block designed as a plug-and-play module for CNN backbones.
    
    This implements a lightweight attention mechanism that:
    1. Reduces channel dimension via 1x1 conv (dim_red)
    2. Applies multi-head self-attention on spatial dimensions
    3. Projects back to original channel dimension
    4. Adds residual connection
    
    Args:
        dim_red: Reduced dimension for attention computation
        reduction_factor: Factor to reduce channels before attention (for bottleneck)
        num_heads: Number of attention heads
        dropout_rate: Dropout rate for attention weights
    """
    
    def __init__(
        self,
        dim_red: int = 128,
        reduction_factor: int = 4,
        num_heads: int = 8,
        dropout_rate: float = 0.0,
        name: str = "mha_block",
        **kwargs
    ):
        super().__init__(name=name, **kwargs)
        self.dim_red = dim_red
        self.reduction_factor = reduction_factor
        self.num_heads = num_heads
        self.dropout_rate = dropout_rate
        
    def build(self, input_shape):
        # input_shape: (batch, height, width, channels)
        self.input_channels = input_shape[-1]
        self.height = input_shape[1]
        self.width = input_shape[2]
        self.num_patches = self.height * self.width
        
        # Channel reduction (bottleneck)
        self.reduced_channels = max(self.input_channels // self.reduction_factor, self.dim_red)
        
        # 1x1 conv for channel reduction
        self.channel_reduce = tf.keras.layers.Conv2D(
            filters=self.reduced_channels,
            kernel_size=1,
            strides=1,
            padding='same',
            use_bias=False,
            name=f"{self.name}_channel_reduce"
        )
        self.reduce_bn = LayerNormalization(name=f"{self.name}_reduce_bn")
        
        # Multi-head attention projections
        self.qkv_proj = Dense(
            self.dim_red * 3,
            use_bias=False,
            name=f"{self.name}_qkv_proj"
        )
        
        # Output projection
        self.out_proj = Dense(
            self.reduced_channels,
            use_bias=False,
            name=f"{self.name}_out_proj"
        )
        self.out_bn = LayerNormalization(name=f"{self.name}_out_bn")
        
        # Channel expansion back to original
        self.channel_expand = tf.keras.layers.Conv2D(
            filters=self.input_channels,
            kernel_size=1,
            strides=1,
            padding='same',
            use_bias=False,
            name=f"{self.name}_channel_expand"
        )
        self.expand_bn = LayerNormalization(name=f"{self.name}_expand_bn")
        
        # Dropout
        self.dropout = tf.keras.layers.Dropout(self.dropout_rate)
        
        super().build(input_shape)
        
    def call(self, inputs, training=None):
        """
        Args:
            inputs: Tensor of shape (batch, height, width, channels)
            training: Boolean for dropout
            
        Returns:
            Tensor of same shape as inputs with attention applied
        """
        # Handle dynamic shapes for cross-platform compatibility
        batch_size = tf.shape(inputs)[0]
        H = tf.shape(inputs)[1]
        W = tf.shape(inputs)[2]
        C = tf.shape(inputs)[3]
        
        # Store residual
        residual = inputs
        
        # Channel reduction
        x = self.channel_reduce(inputs)
        x = self.reduce_bn(x)
        x = tf.nn.relu(x)
        
        # Reshape for attention: (batch, num_patches, reduced_channels)
        num_patches = H * W
        x = tf.reshape(x, [batch_size, num_patches, self.reduced_channels])
        
        # QKV projection
        qkv = self.qkv_proj(x)  # (batch, num_patches, dim_red * 3)
        head_dim = self.dim_red // self.num_heads
        qkv = tf.reshape(qkv, [batch_size, num_patches, 3, self.num_heads, head_dim])
        qkv = tf.transpose(qkv, [2, 0, 3, 1, 4])  # (3, batch, heads, num_patches, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # Scaled dot-product attention
        # q: (batch, heads, num_patches, head_dim)
        # k: (batch, heads, num_patches, head_dim)
        # v: (batch, heads, num_patches, head_dim)
        attn_scores = tf.matmul(q, k, transpose_b=True)  # (batch, heads, num_patches, num_patches)
        attn_scores = attn_scores / tf.math.sqrt(tf.cast(head_dim, tf.float32))
        attn_weights = tf.nn.softmax(attn_scores, axis=-1)
        attn_weights = self.dropout(attn_weights, training=training)
        
        attn_output = tf.matmul(attn_weights, v)  # (batch, heads, num_patches, head_dim)
        attn_output = tf.transpose(attn_output, [0, 2, 1, 3])  # (batch, num_patches, heads, head_dim)
        attn_output = tf.reshape(attn_output, [batch_size, num_patches, self.dim_red])
        
        # Output projection
        attn_output = self.out_proj(attn_output)
        attn_output = self.out_bn(attn_output)
        attn_output = tf.nn.relu(attn_output)
        
        # Reshape back to spatial
        attn_output = tf.reshape(attn_output, [batch_size, H, W, self.reduced_channels])
        
        # Channel expansion
        attn_output = self.channel_expand(attn_output)
        attn_output = self.expand_bn(attn_output)
        
        # Residual connection
        output = Add()([residual, attn_output])
        output = tf.nn.relu(output)
        
        return output
    
    def compute_output_shape(self, input_shape):
        return input_shape
    
    def get_config(self):
        config = super().get_config()
        config.update({
            "dim_red": self.dim_red,
            "reduction_factor": self.reduction_factor,
            "num_heads": self.num_heads,
            "dropout_rate": self.dropout_rate,
        })
        return config


def insert_mha_block(model, insert_after_layer_name, mha_config, new_model_name=None):
    """
    Insert an MHA block after a specific layer in a pre-trained model.
    
    Args:
        model: Base Keras model
        insert_after_layer_name: Name of layer after which to insert MHA
        mha_config: Dict with keys dim_red, reduction_factor, num_heads, dropout_rate
        new_model_name: Name for the new model
        
    Returns:
        New model with MHA block inserted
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
    
    # Insert MHA block
    mha_block = MultiHeadAttentionBlock(
        dim_red=mha_config['dim_red'],
        reduction_factor=mha_config['reduction_factor'],
        num_heads=mha_config['num_heads'],
        dropout_rate=mha_config.get('dropout_rate', 0.0),
        name=f"mha_block_after_{insert_after_layer_name}"
    )
    x = mha_block(x)
    
    # Continue with remaining layers
    for i, layer in enumerate(model.layers):
        if i > insert_idx:
            x = layer(x)
    
    new_model = tf.keras.Model(inputs=model.input, outputs=x, name=new_model_name or f"{model.name}_with_mha")
    return new_model


def get_densenet169_block3_output_layer():
    """Returns the layer name for DenseNet169 block 3 output (before block 4)"""
    return "conv3_block12_concat"  # Last layer of dense block 3


def get_resnet50_block3_output_layer():
    """Returns the layer name for ResNet50 block 3 output (before block 4)"""
    return "conv3_block4_out"  # Last layer of conv3 block


def get_efficientnetv2s_block3_output_layer():
    """Returns the layer name for EfficientNetV2-S block 3 output"""
    # EfficientNetV2-S has different block structure - find the last layer of block 3
    return "block5e_add"  # Approximate - need to verify


def get_mobilenetv2_block3_output_layer():
    """Returns the layer name for MobileNetV2 block 3 output"""
    return "block_13_expand_relu"  # Approximate - need to verify


def get_vgg16_block3_output_layer():
    """Returns the layer name for VGG16 block 3 output"""
    return "block3_pool"  # MaxPool after block 3


# Configuration presets for each model
MHA_CONFIGS = {
    "densenet169": {
        "dim_red": 128,
        "reduction_factor": 10,
        "num_heads": 8,
        "dropout_rate": 0.0,
        "insert_after": "conv3_block12_concat"
    },
    "resnet50": {
        "dim_red": 256,
        "reduction_factor": 4,
        "num_heads": 8,
        "dropout_rate": 0.0,
        "insert_after": "conv3_block4_out"
    },
    "efficientnetv2s": {
        "dim_red": 128,
        "reduction_factor": 1,
        "num_heads": 8,
        "dropout_rate": 0.0,
        "insert_after": "block5e_add"
    },
    "mobilenetv2": {
        "dim_red": 32,
        "reduction_factor": 3,
        "num_heads": 8,
        "dropout_rate": 0.0,
        "insert_after": "block_13_expand_relu"
    },
    "vgg16": {
        "dim_red": 128,
        "reduction_factor": 4,
        "num_heads": 8,
        "dropout_rate": 0.0,
        "insert_after": "block3_pool"
    },
    "densenet201": {
        "dim_red": 128,
        "reduction_factor": 4,
        "num_heads": 8,
        "dropout_rate": 0.0,
        "insert_after": "conv3_block12_concat"
    }
}


if __name__ == "__main__":
    # Test the MHA block
    print("Testing MHA Block...")
    
    # Create dummy input
    dummy_input = tf.random.normal([2, 14, 14, 512])  # DenseNet169 block 3 output shape
    
    # Create MHA block
    mha = MultiHeadAttentionBlock(
        dim_red=128,
        reduction_factor=10,
        num_heads=8
    )
    
    # Build and test
    output = mha(dummy_input)
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}")
    print(f"MHA block params: {mha.count_params()}")
    
    print("\nAll MHA configs:")
    for model_name, config in MHA_CONFIGS.items():
        print(f"  {model_name}: {config}")