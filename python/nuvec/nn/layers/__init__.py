# Ported from MLX 0.33.0 (https://github.com/ml-explore/mlx), MIT License,
# Copyright © 2023 Apple Inc. See LICENSE-MLX in this package.
from nuvec.nn.layers.activations import (
    CELU,
    ELU,
    GELU,
    GLU,
    SELU,
    HardShrink,
    Hardswish,
    HardTanh,
    LeakyReLU,
    LogSigmoid,
    LogSoftmax,
    Mish,
    PReLU,
    ReLU,
    ReLU2,
    ReLU6,
    Sigmoid,
    SiLU,
    Softmax,
    Softmin,
    Softplus,
    Softshrink,
    Softsign,
    Step,
    Tanh,
    celu,
    elu,
    gelu,
    gelu_approx,
    gelu_fast_approx,
    glu,
    hard_shrink,
    hard_tanh,
    hardswish,
    leaky_relu,
    log_sigmoid,
    log_softmax,
    mish,
    prelu,
    relu,
    relu2,
    relu6,
    selu,
    sigmoid,
    silu,
    softmax,
    softmin,
    softplus,
    softshrink,
    softsign,
    step,
    tanh,
)
from nuvec.nn.layers.base import Module
from nuvec.nn.layers.containers import Sequential
from nuvec.nn.layers.convolution import Conv1d, Conv2d, Conv3d
from nuvec.nn.layers.convolution_transpose import (
    ConvTranspose1d,
    ConvTranspose2d,
    ConvTranspose3d,
)
from nuvec.nn.layers.distributed import (
    AllToShardedLinear,
    FullyShardedModule,
    QuantizedAllToShardedLinear,
    QuantizedShardedToAllLinear,
    ShardedToAllLinear,
    fully_shard,
)
from nuvec.nn.layers.dropout import Dropout, Dropout2d, Dropout3d
from nuvec.nn.layers.embedding import Embedding
from nuvec.nn.layers.linear import Bilinear, Identity, Linear
from nuvec.nn.layers.normalization import (
    BatchNorm,
    GroupNorm,
    InstanceNorm,
    LayerNorm,
    RMSNorm,
)
from nuvec.nn.layers.pooling import (
    AvgPool1d,
    AvgPool2d,
    AvgPool3d,
    MaxPool1d,
    MaxPool2d,
    MaxPool3d,
)
from nuvec.nn.layers.positional_encoding import ALiBi, RoPE, SinusoidalPositionalEncoding
from nuvec.nn.layers.quantized import (
    QQLinear,
    QuantizedEmbedding,
    QuantizedLinear,
    quantize,
)
from nuvec.nn.layers.recurrent import GRU, LSTM, RNN
from nuvec.nn.layers.transformer import (
    MultiHeadAttention,
    Transformer,
    TransformerDecoder,
    TransformerDecoderLayer,
    TransformerEncoder,
    TransformerEncoderLayer,
)
from nuvec.nn.layers.upsample import Upsample
