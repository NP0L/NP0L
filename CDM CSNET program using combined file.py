
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow.keras import layers, Model

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

DATA_PATH = r"C:\Users\Tintu\OneDrive\Desktop\NPOL\combined_mnist_fashion"

TRAIN_PATH = os.path.join(DATA_PATH, "combined_train.npy")
TEST_PATH = os.path.join(DATA_PATH, "combined_test.npy")

N = 784
M = 100

TRAIN_LIMIT = 10000
TEST_LIMIT = 100

EPOCHS = 50
BATCH_SIZE = 64
LEARNING_RATE = 0.0001

T = 200
BETA_START = 0.0001
BETA_END = 0.02

OUTPUT_PATH = os.path.join(DATA_PATH, "CDM_CSNet_Results")
os.makedirs(OUTPUT_PATH, exist_ok=True)

print("TensorFlow version:", tf.__version__)
print("Available GPUs:", tf.config.list_physical_devices("GPU"))


def load_images(path, limit):
    data = np.load(path).astype("float32")

    if data.ndim == 2 and data.shape[1] == 784:
        data = data.reshape(-1, 28, 28, 1)
    elif data.ndim == 3:
        data = data[..., np.newaxis]
    elif data.ndim == 4 and data.shape[-1] != 1:
        data = np.mean(data, axis=-1, keepdims=True)

    if data.max() > 1.0:
        data = data / 255.0

    data = np.clip(data, 0.0, 1.0)
    data = data[:limit]

    data = data * 2.0 - 1.0

    return data.astype("float32")


x_train = load_images(TRAIN_PATH, TRAIN_LIMIT)
x_test = load_images(TEST_PATH, TEST_LIMIT)

print("Training data:", x_train.shape)
print("Testing data:", x_test.shape)

if x_train.shape[1:] != (28, 28, 1):
    raise ValueError("Training images must have shape 28x28x1.")

if x_test.shape[1:] != (28, 28, 1):
    raise ValueError("Testing images must have shape 28x28x1.")


random_matrix = np.random.randn(N, M).astype("float32")
Q, _ = np.linalg.qr(random_matrix)

A = Q.T.astype("float32")

np.save(os.path.join(OUTPUT_PATH, "measurement_matrix.npy"), A)

A_T = tf.constant(A.T, dtype=tf.float32)
A_TF = tf.constant(A, dtype=tf.float32)


def compress_images(images):
    flat = images.reshape(-1, N)
    measurements = flat @ A.T
    return measurements.astype("float32")


def back_project(measurements):
    initial = measurements @ A
    return initial.reshape(-1, 28, 28, 1).astype("float32")


y_train = compress_images(x_train)
y_test = compress_images(x_test)

initial_train = back_project(y_train)
initial_test = back_project(y_test)

print("Measurement matrix:", A.shape)
print("Compressed training measurements:", y_train.shape)
print("Back-projected image shape:", initial_train.shape)


def residual_block(x, filters):
    shortcut = x

    h = layers.Conv2D(filters, 3, padding="same")(x)
    h = layers.GroupNormalization(groups=8)(h)
    h = layers.Activation("relu")(h)

    h = layers.Conv2D(filters, 3, padding="same")(h)
    h = layers.GroupNormalization(groups=8)(h)

    if shortcut.shape[-1] != filters:
        shortcut = layers.Conv2D(filters, 1, padding="same")(shortcut)

    h = layers.Add()([shortcut, h])
    h = layers.Activation("relu")(h)

    return h


def build_residual_reconstruction_module():
    image_input = layers.Input(shape=(28, 28, 1))

    x = layers.Conv2D(32, 3, padding="same")(image_input)
    x = layers.Activation("relu")(x)

    x = residual_block(x, 32)
    x = residual_block(x, 32)

    correction = layers.Conv2D(1, 3, padding="same")(x)

    output = layers.Add()([image_input, correction])
    output = layers.Activation("tanh")(output)

    return Model(
        image_input,
        output,
        name="Residual_Reconstruction_Module"
    )


class SinusoidalTimeEmbedding(layers.Layer):
    def __init__(self, dimension):
        super().__init__()
        self.dimension = dimension

    def call(self, timesteps):
        timesteps = tf.cast(tf.reshape(timesteps, [-1]), tf.float32)

        half_dim = self.dimension // 2

        frequencies = tf.exp(
            -np.log(10000.0) *
            tf.range(half_dim, dtype=tf.float32) /
            tf.cast(half_dim - 1, tf.float32)
        )

        angles = timesteps[:, None] * frequencies[None, :]

        embedding = tf.concat(
            [tf.sin(angles), tf.cos(angles)],
            axis=-1
        )

        return embedding


def time_residual_block(x, time_embedding, filters):
    shortcut = x

    h = layers.Conv2D(filters, 3, padding="same")(x)
    h = layers.GroupNormalization(groups=8)(h)

    time_features = layers.Dense(filters)(time_embedding)
    time_features = layers.Reshape((1, 1, filters))(time_features)

    h = layers.Add()([h, time_features])
    h = layers.Activation("swish")(h)

    h = layers.Conv2D(filters, 3, padding="same")(h)
    h = layers.GroupNormalization(groups=8)(h)

    if shortcut.shape[-1] != filters:
        shortcut = layers.Conv2D(filters, 1, padding="same")(shortcut)

    h = layers.Add()([shortcut, h])
    h = layers.Activation("swish")(h)

    return h


def attention_block(x, filters):
    shape = x.shape
    height = int(shape[1])
    width = int(shape[2])

    normalized = layers.GroupNormalization(groups=8)(x)

    flattened = layers.Reshape((height * width, filters))(normalized)

    attention = layers.MultiHeadAttention(
        num_heads=4,
        key_dim=filters // 4
    )(flattened, flattened)

    attention = layers.Reshape((height, width, filters))(attention)

    output = layers.Add()([x, attention])

    return output


def build_conditional_unet():
    noisy_input = layers.Input(shape=(28, 28, 1), name="noisy_image")
    condition_input = layers.Input(shape=(28, 28, 1), name="condition_image")
    time_input = layers.Input(shape=(1,), dtype=tf.int32, name="time_step")

    time_embedding = SinusoidalTimeEmbedding(128)(time_input)
    time_embedding = layers.Dense(128, activation="swish")(time_embedding)
    time_embedding = layers.Dense(128)(time_embedding)

    x = layers.Concatenate()([noisy_input, condition_input])

    x = layers.Conv2D(32, 3, padding="same")(x)

    skip1 = time_residual_block(x, time_embedding, 32)

    x = layers.Conv2D(64, 3, strides=2, padding="same")(skip1)
    skip2 = time_residual_block(x, time_embedding, 64)

    x = attention_block(skip2, 64)

    x = layers.Conv2D(128, 3, strides=2, padding="same")(x)
    x = time_residual_block(x, time_embedding, 128)
    x = time_residual_block(x, time_embedding, 128)

    x = layers.UpSampling2D(interpolation="nearest")(x)
    x = layers.Conv2D(64, 3, padding="same")(x)
    x = layers.Concatenate()([x, skip2])
    x = time_residual_block(x, time_embedding, 64)

    x = layers.UpSampling2D(interpolation="nearest")(x)
    x = layers.Conv2D(32, 3, padding="same")(x)
    x = layers.Concatenate()([x, skip1])
    x = time_residual_block(x, time_embedding, 32)

    output = layers.GroupNormalization(groups=8)(x)
    output = layers.Activation("swish")(output)
    output = layers.Conv2D(1, 3, padding="same")(output)

    return Model(
        [noisy_input, condition_input, time_input],
        output,
        name="Conditional_Diffusion_UNet"
    )


residual_module = build_residual_reconstruction_module()
noise_predictor = build_conditional_unet()

residual_module.summary()
noise_predictor.summary()


betas = np.linspace(
    BETA_START,
    BETA_END,
    T,
    dtype=np.float32
)

alphas = 1.0 - betas
alpha_bars = np.cumprod(alphas).astype("float32")

sqrt_alpha_bars = np.sqrt(alpha_bars)
sqrt_one_minus_alpha_bars = np.sqrt(1.0 - alpha_bars)

betas_tf = tf.constant(betas, dtype=tf.float32)
alphas_tf = tf.constant(alphas, dtype=tf.float32)
alpha_bars_tf = tf.constant(alpha_bars, dtype=tf.float32)

sqrt_alpha_bars_tf = tf.constant(sqrt_alpha_bars, dtype=tf.float32)
sqrt_one_minus_alpha_bars_tf = tf.constant(
    sqrt_one_minus_alpha_bars,
    dtype=tf.float32
)


optimizer = tf.keras.optimizers.Adam(
    learning_rate=LEARNING_RATE
)


@tf.function
def train_step(original_images, compressed_measurements):
    batch_size = tf.shape(original_images)[0]

    initial_image = tf.matmul(
        compressed_measurements,
        A_TF
    )

    initial_image = tf.reshape(
        initial_image,
        (-1, 28, 28, 1)
    )

    timesteps = tf.random.uniform(
        shape=(batch_size,),
        minval=0,
        maxval=T,
        dtype=tf.int32
    )

    noise = tf.random.normal(tf.shape(original_images))

    sqrt_ab = tf.gather(
        sqrt_alpha_bars_tf,
        timesteps
    )
    sqrt_omab = tf.gather(
        sqrt_one_minus_alpha_bars_tf,
        timesteps
    )

    sqrt_ab = tf.reshape(sqrt_ab, (-1, 1, 1, 1))
    sqrt_omab = tf.reshape(sqrt_omab, (-1, 1, 1, 1))

    noisy_images = (
        sqrt_ab * original_images +
        sqrt_omab * noise
    )

    with tf.GradientTape() as tape:
        condition = residual_module(
            initial_image,
            training=True
        )

        predicted_noise = noise_predictor(
            [noisy_images, condition, timesteps[:, None]],
            training=True
        )

        loss = tf.reduce_mean(
            tf.square(noise - predicted_noise)
        )

    variables = (
        residual_module.trainable_variables +
        noise_predictor.trainable_variables
    )

    gradients = tape.gradient(loss, variables)

    optimizer.apply_gradients(
        zip(gradients, variables)
    )

    return loss


train_dataset = tf.data.Dataset.from_tensor_slices(
    (x_train, y_train)
)

train_dataset = train_dataset.shuffle(
    min(len(x_train), 10000),
    seed=SEED
).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


loss_history = []

for epoch in range(EPOCHS):
    epoch_losses = []

    for images, measurements in train_dataset:
        loss = train_step(images, measurements)
        epoch_losses.append(float(loss.numpy()))

    average_loss = float(np.mean(epoch_losses))
    loss_history.append(average_loss)

    print(
        f"Epoch {epoch + 1}/{EPOCHS} "
        f"- Diffusion Loss: {average_loss:.6f}"
    )

    if (epoch + 1) % 10 == 0:
        residual_module.save_weights(
            os.path.join(
                OUTPUT_PATH,
                "residual_module.weights.h5"
            )
        )

        noise_predictor.save_weights(
            os.path.join(
                OUTPUT_PATH,
                "noise_predictor.weights.h5"
            )
        )


def reconstruct_images(measurements, batch_size=8):
    initial = measurements @ A
    initial = initial.reshape(-1, 28, 28, 1).astype("float32")

    reconstructed_batches = []

    for start in range(0, len(initial), batch_size):
        condition_input = initial[start:start + batch_size]

        condition = residual_module(
            condition_input,
            training=False
        )

        current = tf.random.normal(
            shape=tf.shape(condition)
        )

        current_batch = tf.shape(current)[0]

        for step in reversed(range(T)):
            time_steps = tf.fill(
                (current_batch, 1),
                tf.cast(step, tf.int32)
            )

            predicted_noise = noise_predictor(
                [current, condition, time_steps],
                training=False
            )

            alpha = alphas_tf[step]
            beta = betas_tf[step]
            alpha_bar = alpha_bars_tf[step]

            current = (
                1.0 / tf.sqrt(alpha)
            ) * (
                current -
                (beta / tf.sqrt(1.0 - alpha_bar)) *
                predicted_noise
            )

            if step > 0:
                current += tf.sqrt(beta) * tf.random.normal(
                    tf.shape(current)
                )

        current = tf.clip_by_value(current, -1.0, 1.0)
        reconstructed_batches.append(current.numpy())

    return np.concatenate(reconstructed_batches, axis=0)


NUM_TEST_IMAGES = min(8, len(x_test))

test_measurements = y_test[:NUM_TEST_IMAGES]
original_images = x_test[:NUM_TEST_IMAGES]

print("Starting reverse diffusion reconstruction...")

reconstructed_images = reconstruct_images(
    test_measurements,
    batch_size=8
)

initial_images = back_project(test_measurements)


def calculate_metrics(original, reconstructed):
    original = original.reshape(len(original), -1)
    reconstructed = reconstructed.reshape(len(reconstructed), -1)

    error = original - reconstructed

    E = np.sum(error ** 2)
    S = np.sum(original ** 2)

    mse = np.mean(error ** 2)
    nmse = E / (S + 1e-12)
    nmse_db = 10.0 * np.log10(nmse + 1e-12)
    l2_norm = np.linalg.norm(error)

    return E, S, mse, nmse, nmse_db, l2_norm


E, S, MSE, NMSE, NMSE_DB, L2 = calculate_metrics(
    original_images,
    reconstructed_images
)

print("\nCDM-CSNet Evaluation Results")
print("--------------------------------")
print("Number of test images:", NUM_TEST_IMAGES)
print("Number of measurements:", M)
print("Sampling ratio:", M / N * 100, "%")
print("Squared Error (E):", E)
print("Signal Energy (S):", S)
print("MSE:", MSE)
print("NMSE:", NMSE)
print("NMSE (dB):", NMSE_DB)
print("L2 Norm:", L2)


np.save(
    os.path.join(OUTPUT_PATH, "reconstructed_images.npy"),
    reconstructed_images
)

np.save(
    os.path.join(OUTPUT_PATH, "original_test_images.npy"),
    original_images
)

np.save(
    os.path.join(OUTPUT_PATH, "initial_backprojection.npy"),
    initial_images
)

np.save(
    os.path.join(OUTPUT_PATH, "loss_history.npy"),
    np.array(loss_history)
)


plt.figure(figsize=(8, 5))
plt.plot(loss_history)
plt.xlabel("Epoch")
plt.ylabel("Noise Prediction MSE")
plt.title("CDM-CSNet Training Loss")
plt.grid()
plt.savefig(
    os.path.join(OUTPUT_PATH, "training_loss.png")
)
plt.show()


def display_results(original, initial, reconstructed):
    count = len(original)

    plt.figure(figsize=(12, count * 2.5))

    for i in range(count):
        original_display = (original[i].squeeze() + 1.0) / 2.0
        initial_display = (initial[i].squeeze() + 1.0) / 2.0
        reconstructed_display = (
            reconstructed[i].squeeze() + 1.0
        ) / 2.0

        plt.subplot(count, 3, i * 3 + 1)
        plt.imshow(original_display, cmap="gray", vmin=0, vmax=1)
        plt.title("Original")
        plt.axis("off")

        plt.subplot(count, 3, i * 3 + 2)
        plt.imshow(initial_display, cmap="gray", vmin=0, vmax=1)
        plt.title("Back Projection")
        plt.axis("off")

        plt.subplot(count, 3, i * 3 + 3)
        plt.imshow(
            reconstructed_display,
            cmap="gray",
            vmin=0,
            vmax=1
        )
        plt.title("CDM-CSNet Reconstruction")
        plt.axis("off")

    plt.tight_layout()

    plt.savefig(
        os.path.join(OUTPUT_PATH, "reconstruction_comparison.png")
    )

    plt.show()


display_results(
    original_images,
    initial_images,
    reconstructed_images
)

print("\nAll results saved in:")
print(OUTPUT_PATH)
