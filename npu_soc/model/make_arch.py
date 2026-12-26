#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Standard architectures as fully INT8 .tflite files, for speed and bit-exactness tests of the NPU.

MODELS have RANDOM (seeded) weights: operators, shapes and sizes are those of the real networks, the results mean
nothing. PRETRAINED ones have the ImageNet weights that Keras downloads; they are calibrated with crops of the photos
in models/mtcnn/src, and the script prints whether INT8 and float agree on the best class of each photo.
Needs TensorFlow (not in requirements.txt):   python make_arch.py <out dir> [name ...]
"""
import glob, os, sys
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np
import tensorflow as tf
from tensorflow import keras as K
L = K.layers


def cbr(x, c, k=3, s=1, act=True):
    x = L.BatchNormalization()(L.Conv2D(c, k, s, "same", use_bias=False)(x))
    return L.ReLU()(x) if act else x


def resnet(blocks, size, bottleneck=False, classes=1000):
    i = L.Input((size, size, 3), batch_size=1)
    x = L.MaxPool2D(3, 2, "same")(cbr(i, 64, 7, 2))
    for stage, n in enumerate(blocks):
        c = 64 << stage
        for b in range(n):
            s = 2 if stage and not b else 1
            y = cbr(cbr(cbr(x, c, 1), c, 3, s), 4 * c, 1, act=False) if bottleneck else cbr(cbr(x, c, 3, s), c, act=False)
            if s != 1 or x.shape[-1] != y.shape[-1]:
                x = cbr(x, y.shape[-1], 1, s, False)
            x = L.ReLU()(L.Add()([x, y]))
    return K.Model(i, L.Dense(classes)(L.GlobalAveragePooling2D()(x)))


class Upsample(L.Layer):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind

    def call(self, x):
        size = [2 * x.shape[1], 2 * x.shape[2]]
        return (tf.compat.v1.image.resize_nearest_neighbor(x, size) if self.kind == "nearest"
                else tf.compat.v1.image.resize_bilinear(x, size, half_pixel_centers=True))


def unet(size, base, depth, up):
    i = L.Input((size, size, 3), batch_size=1)
    x, skip = i, []
    for d in range(depth):
        x = cbr(cbr(x, base << d), base << d)
        skip.append(x)
        x = L.MaxPool2D()(x)
    x = cbr(cbr(x, base << depth), base << depth)
    for d in reversed(range(depth)):
        c = base << d
        if up == "deconv":
            x = L.Conv2DTranspose(c, 2, 2, "same")(x)
        else:
            x = cbr(Upsample(up)(x), c)
        x = cbr(cbr(L.Concatenate()([skip[d], x]), c), c)
    return K.Model(i, L.Conv2D(1, 1, activation="sigmoid")(x))


class Norm(L.Layer):
    def build(self, s):
        self.g, self.b = self.add_weight(shape=(s[-1],), initializer="ones"), self.add_weight(shape=(s[-1],), initializer="zeros")

    def call(self, x):
        m = tf.reduce_mean(x, -1, keepdims=True)
        v = tf.reduce_mean(tf.math.squared_difference(x, m), -1, keepdims=True)
        return (x - m) * tf.math.rsqrt(v + 1e-3) * self.g + self.b


class Attention(L.Layer):
    """Multi-head self-attention with explicit MATMUL / SOFTMAX."""
    def __init__(self, dim, heads):
        super().__init__()
        self.h, self.d = heads, dim // heads
        self.q, self.k, self.v, self.o = (L.Dense(dim) for _ in range(4))

    def call(self, x):
        n = x.shape[1]
        s = lambda t: tf.transpose(tf.reshape(t, (1, n, self.h, self.d)), (0, 2, 1, 3))
        a = tf.nn.softmax(tf.matmul(s(self.q(x)), s(self.k(x)), transpose_b=True) * self.d ** -0.5)
        return self.o(tf.reshape(tf.transpose(tf.matmul(a, s(self.v(x))), (0, 2, 1, 3)), (1, n, self.h * self.d)))


class Position(L.Layer):
    def build(self, s):
        self.p = self.add_weight(shape=(1, s[1], s[2]), initializer="random_normal")

    def call(self, x):
        return x + self.p


def encoder(x, dim, heads, layers, act):
    x = Position()(x)
    for _ in range(layers):
        x = x + Attention(dim, heads)(Norm()(x))
        x = x + L.Dense(dim)(L.Dense(4 * dim, activation=act)(Norm()(x)))
    return Norm()(x)


def vit(size, patch, dim, heads, layers, act="gelu", classes=1000):
    i = L.Input((size, size, 3), batch_size=1)
    x = L.Reshape(((size // patch) ** 2, dim))(L.Conv2D(dim, patch, patch)(i))
    return K.Model(i, L.Dense(classes)(L.GlobalAveragePooling1D()(encoder(x, dim, heads, layers, act))))


def sequence(steps, feat, dim, heads, layers, act="gelu", classes=12):
    i = L.Input((steps, feat), batch_size=1)
    return K.Model(i, L.Dense(classes)(L.GlobalAveragePooling1D()(encoder(L.Dense(dim)(i), dim, heads, layers, act))))


silu = tf.nn.silu


def cbs(x, c, k=1, s=1):
    return L.Activation(silu)(L.BatchNormalization()(L.Conv2D(c, k, s, "same", use_bias=False)(x)))


def c2f(x, c, n, shortcut):
    y = cbs(x, c)
    parts = [y[..., :c // 2], y[..., c // 2:]]
    for _ in range(n):
        z = cbs(cbs(parts[-1], c // 2, 3), c // 2, 3)
        parts.append(L.Add()([parts[-1], z]) if shortcut else z)
    return cbs(L.Concatenate()(parts), c)


class Decode(L.Layer):
    """YOLOv8 output: box distances as distributions over 16 bins, then centre / size in pixels and class scores."""
    def __init__(self, size, classes):
        super().__init__()
        self.classes, a, st = classes, [], []
        for s in (8, 16, 32):
            g = np.arange(size // s) + .5
            y, x = np.meshgrid(g, g, indexing="ij")
            a.append(np.stack([x, y], -1).reshape(-1, 2)), st.append(np.full((a[-1].shape[0], 1), s))
        self.anchor, self.stride = np.concatenate(a).astype("f")[None] / 40, np.concatenate(st).astype("f")[None] * 40 / size

    def call(self, x):
        x = tf.concat([tf.reshape(t, (1, t.shape[1] * t.shape[2], 64 + self.classes)) for t in x], 1)
        d = tf.nn.softmax(tf.reshape(x[..., :64], (1, x.shape[1], 4, 16)))
        d = tf.squeeze(tf.matmul(d, np.arange(16, dtype="f").reshape(1, 1, 16, 1) / 40), -1)
        lo, hi = self.anchor - d[..., :2], self.anchor + d[..., 2:]
        return tf.concat([(lo + hi) / 2 * self.stride, (hi - lo) * self.stride, tf.sigmoid(x[..., 64:])], -1)


def yolov8n(size, classes=80):
    i = L.Input((size, size, 3), batch_size=1)
    x = c2f(cbs(cbs(i, 16, 3, 2), 32, 3, 2), 32, 1, True)
    p3 = c2f(cbs(x, 64, 3, 2), 64, 2, True)
    p4 = c2f(cbs(p3, 128, 3, 2), 128, 2, True)
    x = cbs(c2f(cbs(p4, 256, 3, 2), 256, 1, True), 128)
    pool = [x]
    for _ in range(3):
        pool.append(L.MaxPool2D(5, 1, "same")(pool[-1]))
    p5 = cbs(L.Concatenate()(pool), 256)
    n4 = c2f(L.Concatenate()([Upsample("nearest")(p5), p4]), 128, 1, False)
    n3 = c2f(L.Concatenate()([Upsample("nearest")(n4), p3]), 64, 1, False)
    n4 = c2f(L.Concatenate()([cbs(n3, 64, 3, 2), n4]), 128, 1, False)
    n5 = c2f(L.Concatenate()([cbs(n4, 128, 3, 2), p5]), 256, 1, False)
    head = [L.Concatenate()([L.Conv2D(64, 1)(cbs(cbs(t, 64, 3), 64, 3)), L.Conv2D(classes, 1)(cbs(cbs(t, 80, 3), 80, 3))]) for t in (n3, n4, n5)]
    return K.Model(i, Decode(size, classes)(head))


def mobilefacenet():
    prelu = lambda x: L.PReLU(shared_axes=(1, 2), alpha_initializer=K.initializers.RandomUniform(.05, .4))(L.BatchNormalization()(x))
    i = L.Input((112, 112, 3), batch_size=1)
    x = prelu(L.Conv2D(64, 3, 2, "same", use_bias=False)(i))
    x = prelu(L.DepthwiseConv2D(3, 1, "same", use_bias=False)(x))
    for t, c, n, s in ((2, 64, 5, 2), (4, 128, 1, 2), (2, 128, 6, 1), (4, 128, 1, 2), (2, 128, 2, 1)):
        for b in range(n):
            y = prelu(L.Conv2D(t * x.shape[-1], 1, use_bias=False)(x))
            y = prelu(L.DepthwiseConv2D(3, 1 if b else s, "same", use_bias=False)(y))
            y = L.BatchNormalization()(L.Conv2D(c, 1, use_bias=False)(y))
            x = L.Add()([x, y]) if y.shape == x.shape else y
    x = prelu(L.Conv2D(512, 1, use_bias=False)(x))
    x = L.BatchNormalization()(L.DepthwiseConv2D(7, use_bias=False)(x))
    x = L.Flatten()(L.BatchNormalization()(L.Conv2D(128, 1, use_bias=False)(x)))
    return K.Model(i, L.Lambda(lambda v: tf.math.l2_normalize(v, -1))(x))


def espcn(size, scale):
    i = L.Input((size, size, 3), batch_size=1)
    x = L.Conv2D(32, 3, padding="same", activation="tanh")(L.Conv2D(64, 5, padding="same", activation="tanh")(i))
    return K.Model(i, L.Lambda(lambda v: tf.nn.depth_to_space(v, scale))(L.Conv2D(3 * scale ** 2, 3, padding="same")(x)))


def deeplab(size, classes=21):
    """MobileNet-like encoder with atrous spatial pyramid pooling."""
    i = L.Input((size, size, 3), batch_size=1)
    x = cbr(i, 32, 3, 2)
    for c, s, d in ((64, 1, 1), (128, 2, 1), (128, 1, 1), (256, 2, 1), (256, 1, 1), (256, 1, 2), (256, 1, 2)):
        x = L.ReLU(6.)(L.BatchNormalization()(L.DepthwiseConv2D(3, s, "same", dilation_rate=d, use_bias=False)(x)))
        x = cbr(x, c, 1)
        low = x if x.shape[1] == size // 4 else low if size // 4 > x.shape[1] else None
    n = x.shape[1]
    resize = lambda v, to: L.Lambda(lambda t: tf.compat.v1.image.resize_bilinear(t, (to, to), half_pixel_centers=True))(v)
    aspp = [cbr(x, 64, 1), resize(cbr(L.GlobalAveragePooling2D(keepdims=True)(x), 64, 1), n)]
    for d in (2, 4, 6):
        aspp.append(L.ReLU()(L.BatchNormalization()(L.Conv2D(64, 3, padding="same", dilation_rate=d, use_bias=False)(x))))
    x = resize(cbr(L.Concatenate()(aspp), 64, 1), size // 4)
    x = cbr(L.Concatenate()([x, cbr(low, 24, 1)]), 64)
    return K.Model(i, resize(L.Conv2D(classes, 1)(x), size))


def tcn(steps, feat, channels, classes=10):
    """Temporal convolutional network: causal, dilated 1-D convolutions."""
    i = L.Input((steps, feat), batch_size=1)
    x = L.Conv1D(channels, 1)(i)
    for d in (1, 2, 4, 8, 16, 32):
        y = L.ReLU()(L.Conv1D(channels, 3, padding="causal", dilation_rate=d)(x))
        x = L.ReLU()(L.Add()([x, L.Conv1D(channels, 3, padding="causal", dilation_rate=d)(y)]))
    return K.Model(i, L.Dense(classes)(x[:, -1]))


def convtasnet(samples, win=32, filters=128, bottleneck=64, hidden=128, blocks=7, repeats=2):
    """Causal Conv-TasNet for one speaker (speech enhancement) on the 16 kHz waveform: learned encoder, TCN of pointwise and dilated
    depthwise convolutions, mask, transposed convolution. Batch normalisation (a global layer norm is not causal) comes before the activation: only then does
    the TFLite converter fold it into the convolution, otherwise every block gets a MUL and an ADD more."""
    hop = win // 2
    act = lambda x: L.PReLU(shared_axes=[1, 2], alpha_initializer=K.initializers.Constant(.25))(x)
    i = L.Input((samples, 1), batch_size=1)
    w = L.ReLU()(L.Conv1D(filters, win, hop, use_bias=False)(L.ZeroPadding1D((win - hop, 0))(i)))
    x = L.Conv1D(bottleneck, 1)(w)
    for _ in range(repeats):
        for d in range(blocks):
            y = act(L.BatchNormalization()(L.Conv1D(hidden, 1)(x)))
            y = L.DepthwiseConv1D(3, dilation_rate=1 << d)(L.ZeroPadding1D((2 << d, 0))(y))
            y = act(L.BatchNormalization()(y))
            x = L.Add()([x, L.Conv1D(bottleneck, 1)(y)])
    m = L.Conv1D(filters, 1, activation="sigmoid")(act(x))
    y = L.Conv1DTranspose(1, win, hop, use_bias=False)(L.Multiply()([w, m]))
    return K.Model(i, y[:, :samples])


def matchboxnet(steps=128, feat=64, c=64, classes=30):
    """MatchboxNet-3x2x64 (speech commands): 1-D separable convolutions with long kernels."""
    def sep(x, c, k, s=1, d=1, act=True):
        x = L.DepthwiseConv1D(k, s, "same", dilation_rate=d, use_bias=False)(x)
        x = L.BatchNormalization()(L.Conv1D(c, 1, use_bias=False)(x))
        return L.ReLU()(x) if act else x
    i = L.Input((steps, feat), batch_size=1)
    x = sep(i, 128, 11, 2)
    for k in (13, 15, 17):
        r = L.BatchNormalization()(L.Conv1D(c, 1, use_bias=False)(x))
        x = L.ReLU()(L.Add()([r, sep(sep(x, c, k), c, k, act=False)]))
    x = L.ReLU()(L.BatchNormalization()(L.Conv1D(128, 1, use_bias=False)(sep(x, 128, 29, d=2))))
    return K.Model(i, L.GlobalAveragePooling1D()(L.Conv1D(classes, 1)(x)))


def causal(x, k, s=1, d=1):
    return L.ZeroPadding1D(((k - 1) * d + 1 - s, 0))(x)


def dstcn(steps=256, feat=40, c=96, classes=12):
    """Causal TCN of depthwise-separable convolutions with long kernels: a score per frame (keywords, voice activity) from filterbank features."""
    def sep(x, k, d, act=True):
        x = L.DepthwiseConv1D(k, dilation_rate=d, use_bias=False)(causal(x, k, 1, d))
        x = L.BatchNormalization()(L.Conv1D(c, 1, use_bias=False)(x))
        return L.ReLU()(x) if act else x
    i = L.Input((steps, feat), batch_size=1)
    x = L.ReLU()(L.BatchNormalization()(L.Conv1D(c, 5, 2, use_bias=False)(causal(i, 5, 2))))
    for k, d in ((9, 1), (11, 2), (13, 4), (17, 8)):
        x = L.ReLU()(L.Add()([x, sep(sep(x, k, d), k, d, False)]))
    return K.Model(i, L.Conv1D(classes, 1, activation="sigmoid")(x))


def unet1d(steps=1024, c=24, depth=3):
    """Causal 1-D U-Net on a waveform: strided convolutions down, transposed convolutions up, skip connections."""
    act = lambda x: L.ReLU()(L.BatchNormalization()(x))
    i = L.Input((steps, 1), batch_size=1)
    x, skips = act(L.Conv1D(c, 7)(causal(i, 7))), []
    for n in range(depth):
        skips.append(x)
        x = act(L.Conv1D(c << (n + 1), 8, 4)(causal(x, 8, 4)))
    x = act(L.Conv1D(c << depth, 3, dilation_rate=2)(causal(x, 3, 1, 2)))
    for n in reversed(range(depth)):
        t = x.shape[1] * 4
        x = L.Concatenate()([act(L.Conv1DTranspose(c << n, 8, 4)(x))[:, :t], skips[n]])      # cut after the normalisation, or it stays a MUL and an ADD
        x = act(L.Conv1D(c << n, 3)(causal(x, 3)))
    return K.Model(i, L.Conv1D(1, 1, activation="tanh")(x))


def eegnet(leads, samples, f1=8, d=2, f2=16, classes=5):
    """EEGNet (Lawhern et al., 2018) for signals of several leads; a lead is a row, time runs along the columns: long filters in time, then d filters
    over all leads for each of them (a depth multiplier), then a separable convolution. ReLU instead of ELU, which the converter leaves in floating point."""
    i = L.Input((leads, samples, 1), batch_size=1)
    x = L.BatchNormalization()(L.Conv2D(f1, (1, 64), padding="same", use_bias=False)(i))
    x = L.BatchNormalization()(L.DepthwiseConv2D((leads, 1), depth_multiplier=d, use_bias=False)(x))
    x = L.AveragePooling2D((1, 4))(L.ReLU()(x))
    x = L.BatchNormalization()(L.SeparableConv2D(f2, (1, 16), padding="same", use_bias=False)(x))
    x = L.AveragePooling2D((1, 4))(L.ReLU()(x))
    return K.Model(i, L.Dense(classes)(L.Flatten()(x)))


def gru(steps, feat, units, classes=12):
    i = L.Input((steps, feat), batch_size=1)
    return K.Model(i, L.Dense(classes)(L.GRU(units, unroll=True)(i)))


class WindowAttention(L.Layer):
    """Self-attention within (shifted) windows."""
    def __init__(self, dim, heads, window, shift):
        super().__init__()
        self.w, self.s, self.a = window, shift, Attention(dim, heads)
        self.h, self.d = heads, dim // heads

    def call(self, x):
        _, n, _, c = x.shape
        w, k, a = self.w, n // self.w, self.a
        if self.s:
            x = tf.roll(x, (-self.s, -self.s), (1, 2))
        x = tf.reshape(tf.transpose(tf.reshape(x, (k, w, k, w, c)), (0, 2, 1, 3, 4)), (k * k, w * w, c))
        s = lambda t: tf.transpose(tf.reshape(t, (k * k, w * w, self.h, self.d)), (0, 2, 1, 3))
        m = tf.nn.softmax(tf.matmul(s(a.q(x)), s(a.k(x)), transpose_b=True) * self.d ** -0.5)
        x = a.o(tf.reshape(tf.transpose(tf.matmul(m, s(a.v(x))), (0, 2, 1, 3)), (k * k, w * w, c)))
        x = tf.reshape(tf.transpose(tf.reshape(x, (k, k, w, w, c)), (0, 2, 1, 3, 4)), (1, n, n, c))
        return tf.roll(x, (self.s, self.s), (1, 2)) if self.s else x


def swin(size, dim, depths, window=4, classes=1000):
    i = L.Input((size, size, 3), batch_size=1)
    x = Norm()(L.Conv2D(dim, 4, 4)(i))
    for stage, n in enumerate(depths):
        c = dim << stage
        if stage:                                        # patch merging
            x = L.Dense(c, use_bias=False)(Norm()(L.Lambda(lambda t: tf.nn.space_to_depth(t, 2))(x)))
        for b in range(n):
            x = x + WindowAttention(c, c // 24, window, window // 2 * (b % 2))(Norm()(x))
            x = x + L.Dense(c)(L.Dense(4 * c, activation="gelu")(Norm()(x)))
    return K.Model(i, L.Dense(classes)(L.GlobalAveragePooling2D()(Norm()(x))))


MODELS = {
    "resnet18_128": lambda: resnet((2, 2, 2, 2), 128),
    "resnet50_96": lambda: resnet((3, 4, 6, 3), 96, True),       # 128 x 128 needs 1 MB of tensor memory
    "unet_deconv_96": lambda: unet(96, 16, 3, "deconv"),
    "unet_nearest_96": lambda: unet(96, 16, 3, "nearest"),
    "unet_bilinear_96": lambda: unet(96, 16, 3, "bilinear"),
    "vit_tiny_96": lambda: vit(96, 16, 192, 3, 12),              # DeiT-Tiny layout on a 96 x 96 image
    "transformer_seq128": lambda: sequence(128, 40, 128, 4, 2),  # 128 time steps of 40 features
    "yolov8n_320": lambda: yolov8n(320),
    "mobilefacenet_112": mobilefacenet,
    "deeplab_aspp_192": lambda: deeplab(192),
    "espcn_x3_96": lambda: espcn(96, 3),                         # super-resolution, 96 x 96 to 288 x 288
    "swin_micro_128": lambda: swin(128, 48, (2, 2, 2)),
    "tcn_seq256": lambda: tcn(256, 16, 64),
    "gru_seq32": lambda: gru(32, 40, 64),
    "eegnet_12x5000": lambda: eegnet(12, 5000),                  # 12-lead ECG, 10 s at 500 Hz: more columns than an engine counts, 4992 inputs of the dense layer
    "convtasnet_causal": lambda: convtasnet(8000),               # 0.5 s of speech at 16 kHz
    "matchboxnet_3x2x64": matchboxnet,
    "dstcn_causal": dstcn,
    "unet1d_causal": unet1d,
}
A = K.applications
PRETRAINED = {                                                   # model, preprocessing: photo 0..255 -> input
    "mobilenet_v3_small_224": (lambda: A.MobileNetV3Small((224, 224, 3)), lambda x: x),
    "efficientnet_b0_224": (lambda: A.EfficientNetB0(), lambda x: x),
    "densenet121_224": (lambda: A.DenseNet121(), A.densenet.preprocess_input),
    "inception_v3_299": (lambda: A.InceptionV3(), A.inception_v3.preprocess_input),
    "convnext_tiny_224": (lambda: A.ConvNeXtTiny(), lambda x: x),
}


def crops(size, n):
    """n random crops of the test photos, float32 0..255: a small calibration set."""
    rng = np.random.default_rng(1)
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../models/mtcnn/src")
    photos = [tf.io.decode_jpeg(open(f, "rb").read(), 3).numpy() for f in sorted(glob.glob(root + "/*.jpg"))]
    for k in range(n):
        p = photos[k % len(photos)]
        if k >= len(photos):
            s = int(min(p.shape[:2]) * rng.uniform(.3, 1))
            y, x = rng.integers(0, p.shape[0] - s + 1), rng.integers(0, p.shape[1] - s + 1)
            p = p[y:y + s, x:x + s, ::rng.choice((-1, 1))]
        yield tf.image.resize(p, (int(size), int(size)), antialias=True).numpy()[None]


def fixed(m):
    """The same model for exactly one image."""
    i = L.Input(m.input_shape[1:], batch_size=1)
    return K.Model(i, m(i))


def convert(m, samples):
    c = tf.lite.TFLiteConverter.from_keras_model(m)
    c.optimizations = [tf.lite.Optimize.DEFAULT]
    c.representative_dataset = lambda: ([x.astype(np.float32)] for x in samples)
    c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    c.inference_input_type = c.inference_output_type = tf.int8
    return c.convert()


def pretrained(name):
    make, prep = PRETRAINED[name]
    m = make()
    size = m.input_shape[1]
    samples = [prep(x.copy()) for x in crops(size, 60)]
    blob = convert(fixed(m), samples)
    t = tf.lite.Interpreter(model_content=blob, num_threads=4, experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    t.allocate_tensors()
    i, o = t.get_input_details()[0], t.get_output_details()[0]
    same = 0
    for x in samples:
        s, z = i["quantization"]
        t.set_tensor(i["index"], np.clip(np.round(x / s + z), -128, 127).astype(np.int8))
        t.invoke()
        same += int(t.get_tensor(o["index"]).argmax()) == int(m(x, training=False).numpy().argmax())
    s, z = i["quantization"]
    return m, blob, np.clip(np.round(samples[0] / s + z), -128, 127).astype(np.int8), f", INT8 and float agree on {same} of {len(samples)} image crops"


def random_weights(name):
    m = MODELS[name]()
    rng = np.random.default_rng(1)
    for l in m.layers:           # plausible batch statistics, so that the folded weights are well scaled
        if isinstance(l, L.BatchNormalization):
            g, b, mu, var = l.get_weights()
            l.set_weights([g, rng.normal(0, .3, b.shape), mu, var * 1.5])
    shape = (1,) + tuple(m.input_shape[1:])
    return m, convert(m, [rng.normal(0, .5, shape).clip(-1, 1) for _ in range(8)]), None, ""


def main():
    out = sys.argv[1]
    for name in sys.argv[2:] or [*MODELS, *PRETRAINED]:
        K.utils.set_random_seed(1)
        m, blob, image, note = pretrained(name) if name in PRETRAINED else random_weights(name)
        open(f"{out}/{name}.tflite", "wb").write(blob)
        if image is not None:
            image.tofile(f"{out}/{name}.in")         # with the preprocessing of this model
        print(f"{name}: {m.count_params() / 1e6:.2f} M parameters, {len(blob) / 1e6:.2f} MB{note}", flush=True)


if __name__ == "__main__":
    main()
