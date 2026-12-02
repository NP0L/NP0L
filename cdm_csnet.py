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

IMAGE_SIZE = 28
N = IMAGE_SIZE * IMAGE_SIZE
M = 100

TRAIN_LIMIT = 2000
TEST_LIMIT = 200
EPOCHS = 50
BATCH_SIZE = 16
LEARNING_RATE = 0.0001

T = 50
OUTPUT_PATH = os.path.join(DATA_PATH, "CDM_CSNet_Fixed_Results")
os.makedirs(OUTPUT_PATH, exist_ok=True)

print("TensorFlow:", tf.__version__)
print("GPUs:", tf.config.list_physical_devices("GPU"))
print("Loading datasets...", flush=True)


def load_images(path, limit, seed):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset file not found: {path}")

    data = np.load(path, allow_pickle=False)
    data = np.asarray(data, dtype=np.float32)

    if data.ndim == 2 and data.shape[1] == N:
        data = data.reshape(-1, IMAGE_SIZE, IMAGE_SIZE, 1)
    elif data.ndim == 3:
        data = data[..., np.newaxis]
    elif data.ndim == 4:
        if data.shape[-1] == 1:
            pass
        elif data.shape[1] == 1:
            data = np.transpose(data, (0, 2, 3, 1))
        else:
            data = np.mean(data[..., :3], axis=-1, keepdims=True)
    else:
        raise ValueError(
            f"Unsupported dataset shape {data.shape}. "
            "Expected (count,784), (count,28,28), or image arrays."
        )

    if data.shape[1:] != (IMAGE_SIZE, IMAGE_SIZE, 1):
        raise ValueError(f"Expected 28x28 grayscale images, got {data.shape[1:]}")

    data_min = float(np.min(data))
    data_max = float(np.max(data))

    if data_min >= 0.0 and data_max <= 1.0:
        data = data * 2.0 - 1.0
    elif data_min >= 0.0 and data_max <= 255.0:
        data = data / 127.5 - 1.0
    elif data_min >= -1.0 and data_max <= 1.0:
        pass
    else:
        raise ValueError(
            f"Unexpected pixel range [{data_min}, {data_max}]. "
            "Check the dataset before normalization."
        )

    rng = np.random.default_rng(seed)
    count = min(limit, len(data))
    indices = rng.choice(len(data), size=count, replace=False)
    data = data[indices]

    return data.astype(np.float32)


x_train = load_images(TRAIN_PATH, TRAIN_LIMIT, SEED)
x_test = load_images(TEST_PATH, TEST_LIMIT, SEED + 1)

print("Training images:", x_train.shape)
print("Testing images:", x_test.shape)
print("Training pixel range:", float(x_train.min()), float(x_train.max()))
print("Testing pixel range:", float(x_test.min()), float(x_test.max()))

if len(x_train) < BATCH_SIZE:
    raise ValueError("Training dataset is smaller than the batch size.")


random_matrix = np.random.default_rng(SEED).standard_normal((N, M))
Q, _ = np.linalg.qr(random_matrix)
A = Q.T.astype(np.float32)

np.save(os.path.join(OUTPUT_PATH, "measurement_matrix.npy"), A)

A_TF = tf.constant(A, dtype=tf.float32)


def compress_images(images):
    flat = images.reshape(len(images), N)
    return (flat @ A.T).astype(np.float32)


def back_project(measurements):
    initial = measurements @ A
    return initial.reshape(-1, IMAGE_SIZE, IMAGE_SIZE, 1).astype(np.float32)


y_train = compress_images(x_train)
y_test = compress_images(x_test)

initial_train = back_project(y_train)
initial_test = back_project(y_test)

print("Measurement matrix:", A.shape)
print("Training measurements:", y_train.shape)
print("Back-projection:", initial_train.shape)


def residual_block(x, filters):
    shortcut = x

    h = layers.Conv2D(filters, 3, padding="same")(x)
    h = layers.GroupNormalization(groups=8)(h)
    h = layers.Activation("swish")(h)

    h = layers.Conv2D(filters, 3, padding="same")(h)
    h = layers.GroupNormalization(groups=8)(h)

    if shortcut.shape[-1] != filters:
        shortcut = layers.Conv2D(filters, 1, padding="same")(shortcut)

    h = layers.Add()([shortcut, h])
    return layers.Activation("swish")(h)


def build_residual_reconstruction_module():
    image_input = layers.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 1))

    x = layers.Conv2D(32, 3, padding="same")(image_input)
    x = layers.Activation("swish")(x)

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
    def __init__(self, dimension, **kwargs):
        super().__init__(**kwargs)
        self.dimension = dimension

    def call(self, timesteps):
        timesteps = tf.cast(tf.reshape(timesteps, [-1]), tf.float32)
        half_dim = self.dimension // 2

        frequencies = tf.exp(
            -np.log(10000.0) *
            tf.range(half_dim, dtype=tf.float32) /
            tf.cast(max(half_dim - 1, 1), tf.float32)
        )

        angles = timesteps[:, None] * frequencies[None, :]
        return tf.concat([tf.sin(angles), tf.cos(angles)], axis=-1)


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
    return layers.Activation("swish")(h)


def attention_block(x, filters):
    height = int(x.shape[1])
    width = int(x.shape[2])

    normalized = layers.GroupNormalization(groups=8)(x)
    flattened = layers.Reshape((height * width, filters))(normalized)

    attention = layers.MultiHeadAttention(
        num_heads=4,
        key_dim=filters // 4
    )(flattened, flattened)

    attention = layers.Reshape((height, width, filters))(attention)
    return layers.Add()([x, attention])


def build_conditional_unet():
    noisy_input = layers.Input(
        shape=(IMAGE_SIZE, IMAGE_SIZE, 1),
        name="noisy_image"
    )
    condition_input = layers.Input(
        shape=(IMAGE_SIZE, IMAGE_SIZE, 1),
        name="measurement_guidance"
    )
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

    x = layers.GroupNormalization(groups=8)(x)
    x = layers.Activation("swish")(x)
    output = layers.Conv2D(1, 3, padding="same")(x)

    return Model(
        [noisy_input, condition_input, time_input],
        output,
        name="Conditional_Diffusion_UNet"
    )


residual_module = build_residual_reconstruction_module()
noise_predictor = build_conditional_unet()

print("Residual module parameters:", residual_module.count_params())
print("Conditional U-Net parameters:", noise_predictor.count_params())


def cosine_beta_schedule(timesteps, offset=0.008):
    steps = timesteps + 1
    x = np.linspace(0, timesteps, steps, dtype=np.float64)

    alphas_cumprod = np.cos(
        ((x / timesteps) + offset) / (1.0 + offset) * np.pi * 0.5
    ) ** 2

    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]

    betas = 1.0 - (
        alphas_cumprod[1:] / alphas_cumprod[:-1]
    )

    return np.clip(betas, 1e-5, 0.999).astype(np.float32)


betas = cosine_beta_schedule(T)
alphas = 1.0 - betas
alpha_bars = np.cumprod(alphas).astype(np.float32)
alpha_bars_previous = np.append(1.0, alpha_bars[:-1]).astype(np.float32)

posterior_variance = (
    betas * (1.0 - alpha_bars_previous) /
    (1.0 - alpha_bars)
).astype(np.float32)

sqrt_alpha_bars = np.sqrt(alpha_bars).astype(np.float32)
sqrt_one_minus_alpha_bars = np.sqrt(1.0 - alpha_bars).astype(np.float32)

betas_tf = tf.constant(betas, dtype=tf.float32)
alphas_tf = tf.constant(alphas, dtype=tf.float32)
alpha_bars_tf = tf.constant(alpha_bars, dtype=tf.float32)
alpha_bars_previous_tf = tf.constant(alpha_bars_previous, dtype=tf.float32)
posterior_variance_tf = tf.constant(posterior_variance, dtype=tf.float32)
sqrt_alpha_bars_tf = tf.constant(sqrt_alpha_bars, dtype=tf.float32)
sqrt_one_minus_alpha_bars_tf = tf.constant(
    sqrt_one_minus_alpha_bars,
    dtype=tf.float32
)

print("Cosine schedule final alpha_bar:", float(alpha_bars[-1]))


optimizer = tf.keras.optimizers.Adam(
    learning_rate=LEARNING_RATE
)


@tf.function
def train_step(original_images, compressed_measurements):
    batch_size = tf.shape(original_images)[0]

    initial_image = tf.matmul(compressed_measurements, A_TF)
    initial_image = tf.reshape(
        initial_image,
        (-1, IMAGE_SIZE, IMAGE_SIZE, 1)
    )

    timesteps = tf.random.uniform(
        shape=(batch_size,),
        minval=0,
        maxval=T,
        dtype=tf.int32
    )

    noise = tf.random.normal(tf.shape(original_images))

    sqrt_ab = tf.reshape(
        tf.gather(sqrt_alpha_bars_tf, timesteps),
        (-1, 1, 1, 1)
    )
    sqrt_omab = tf.reshape(
        tf.gather(sqrt_one_minus_alpha_bars_tf, timesteps),
        (-1, 1, 1, 1)
    )

    noisy_images = sqrt_ab * original_images + sqrt_omab * noise

    with tf.GradientTape() as tape:
        condition = residual_module(initial_image, training=True)

        predicted_noise = noise_predictor(
            [noisy_images, condition, timesteps[:, None]],
            training=True
        )

        loss = tf.reduce_mean(tf.square(noise - predicted_noise))

    variables = (
        residual_module.trainable_variables +
        noise_predictor.trainable_variables
    )

    gradients = tape.gradient(loss, variables)
    gradients_and_variables = [
        (g, v) for g, v in zip(gradients, variables) if g is not None
    ]
    optimizer.apply_gradients(gradients_and_variables)

    return loss


train_dataset = tf.data.Dataset.from_tensor_slices((x_train, y_train))
train_dataset = train_dataset.shuffle(
    buffer_size=min(len(x_train), 10000),
    seed=SEED,
    reshuffle_each_iteration=True
)
train_dataset = train_dataset.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

loss_history = []

print("Starting training...", flush=True)

for epoch in range(EPOCHS):
    epoch_losses = []

    for batch_index, (images, measurements) in enumerate(train_dataset):
        loss = train_step(images, measurements)
        epoch_losses.append(float(loss.numpy()))

    average_loss = float(np.mean(epoch_losses))
    loss_history.append(average_loss)

    print(
        f"Epoch {epoch + 1}/{EPOCHS} "
        f"- Diffusion noise MSE: {average_loss:.6f}",
        flush=True
    )

    if (epoch + 1) % 10 == 0 or epoch + 1 == EPOCHS:
        residual_module.save_weights(
            os.path.join(OUTPUT_PATH, "residual_module.weights.h5")
        )
        noise_predictor.save_weights(
            os.path.join(OUTPUT_PATH, "noise_predictor.weights.h5")
        )
        np.save(
            os.path.join(OUTPUT_PATH, "loss_history.npy"),
            np.asarray(loss_history, dtype=np.float32)
        )


def reconstruct_images(measurements, batch_size=8):
    initial = back_project(measurements)
    reconstructed_batches = []

    for start in range(0, len(initial), batch_size):
        condition_input = initial[start:start + batch_size]

        condition = residual_module(
            condition_input,
            training=False
        )

        current = tf.random.normal(tf.shape(condition))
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

            alpha_t = alphas_tf[step]
            beta_t = betas_tf[step]
            alpha_bar_t = alpha_bars_tf[step]
            alpha_bar_previous_t = alpha_bars_previous_tf[step]

            predicted_x0 = (
                current -
                tf.sqrt(1.0 - alpha_bar_t) * predicted_noise
            ) / tf.sqrt(alpha_bar_t)

            predicted_x0 = tf.clip_by_value(predicted_x0, -1.0, 1.0)

            coef_x0 = (
                beta_t * tf.sqrt(alpha_bar_previous_t) /
                (1.0 - alpha_bar_t)
            )
            coef_xt = (
                (1.0 - alpha_bar_previous_t) * tf.sqrt(alpha_t) /
                (1.0 - alpha_bar_t)
            )

            posterior_mean = (
                coef_x0 * predicted_x0 +
                coef_xt * current
            )

            if step > 0:
                noise = tf.random.normal(tf.shape(current))
                current = (
                    posterior_mean +
                    tf.sqrt(posterior_variance_tf[step]) * noise
                )
            else:
                current = posterior_mean

        current = tf.clip_by_value(current, -1.0, 1.0)
        reconstructed_batches.append(current.numpy())

        print(
            f"Reconstructed {min(start + batch_size, len(initial))}"
            f"/{len(initial)} test images",
            flush=True
        )

    return np.concatenate(reconstructed_batches, axis=0)


print("Starting reverse diffusion reconstruction...", flush=True)
reconstructed_images = reconstruct_images(y_test, batch_size=8)
guidance_images = residual_module(initial_test, training=False).numpy()


def calculate_metrics(original, reconstructed):
    original = original.reshape(len(original), -1)
    reconstructed = reconstructed.reshape(len(reconstructed), -1)

    error = original - reconstructed
    E = float(np.sum(error ** 2))
    S = float(np.sum(original ** 2))
    mse = float(np.mean(error ** 2))
    nmse = float(E / (S + 1e-12))
    nmse_db = float(10.0 * np.log10(nmse + 1e-12))
    l2_norm = float(np.linalg.norm(error))

    return E, S, mse, nmse, nmse_db, l2_norm


def print_metrics(name, original, reconstructed):
    E, S, mse, nmse, nmse_db, l2_norm = calculate_metrics(
        original,
        reconstructed
    )

    print(f"\n{name}")
    print("-" * len(name))
    print("Images:", len(original))
    print("Squared Error (E):", E)
    print("Signal Energy (S):", S)
    print("MSE:", mse)
    print("NMSE:", nmse)
    print("NMSE (dB):", nmse_db)
    print("L2 Norm:", l2_norm)


print_metrics("Back Projection Metrics", x_test, initial_test)
print_metrics("Residual Guidance Metrics", x_test, guidance_images)
print_metrics("Final CDM-CSNet Metrics", x_test, reconstructed_images)


np.save(os.path.join(OUTPUT_PATH, "reconstructed_images.npy"), reconstructed_images)
np.save(os.path.join(OUTPUT_PATH, "original_test_images.npy"), x_test)
np.save(os.path.join(OUTPUT_PATH, "initial_backprojection.npy"), initial_test)
np.save(os.path.join(OUTPUT_PATH, "guidance_images.npy"), guidance_images)
np.save(os.path.join(OUTPUT_PATH, "loss_history.npy"), np.asarray(loss_history))


plt.figure(figsize=(8, 5))
plt.plot(loss_history)
plt.xlabel("Epoch")
plt.ylabel("Noise Prediction MSE")
plt.title("CDM-CSNet Training Loss")
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_PATH, "training_loss.png"), dpi=200)
plt.show()


def display_results(original, initial, guidance, reconstructed, count=8):
    count = min(count, len(original))
    plt.figure(figsize=(12, count * 2.6))

    for i in range(count):
        images = [
            (original[i].squeeze() + 1.0) / 2.0,
            (initial[i].squeeze() + 1.0) / 2.0,
            (guidance[i].squeeze() + 1.0) / 2.0,
            (reconstructed[i].squeeze() + 1.0) / 2.0
        ]

        titles = [
            "Original",
            "Back Projection",
            "Residual Guidance",
            "CDM-CSNet Reconstruction"
        ]

        for j in range(4):
            plt.subplot(count, 4, i * 4 + j + 1)
            plt.imshow(images[j], cmap="gray", vmin=0, vmax=1)
            plt.title(titles[j])
            plt.axis("off")

    plt.tight_layout()
    plt.savefig(
        os.path.join(OUTPUT_PATH, "reconstruction_comparison.png"),
        dpi=200
    )
    plt.show()


display_results(
    x_test,
    initial_test,
    guidance_images,
    reconstructed_images,
    count=8
)

print("\nAll results saved in:")
print(OUTPUT_PATH)
