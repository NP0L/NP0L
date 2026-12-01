
# Hi there 👋

# CDM-CSNet: Image Reconstruction from Compressed Measurements

## Project Overview

This project implements a Conditional Diffusion Model-based Image Compressive Sensing Reconstruction Network (CDM-CSNet).

The main objective is to reconstruct images from compressed measurements using a Residual Reconstruction Module and a Conditional Diffusion Model.

## Dataset

The dataset used for this project can be accessed through the following Google Drive link:

**[Download Dataset](https://drive.google.com/file/d/143zNbgzDcD-lkBB5KxhVhj3jiqFAzMLj/view?usp=drivesdk)**

## Technologies Used

- Python
- TensorFlow
- Keras
- NumPy
- Matplotlib

## Program Implementation Workflow

### 1. Import Libraries
Import the required Python libraries, including NumPy, TensorFlow, Keras, Matplotlib, and OS.

### 2. Load Dataset
- Load the training and testing datasets.
- Read the image arrays from the `.npy` files.
- Separate training and testing samples.
- Verify dataset dimensions.

### 3. Image Preprocessing
- Reshape images into the required dimensions.
- Normalize pixel values to the range `[-1, 1]`.
- Convert images into the required format.

### 4. Generate Measurement Matrix

Generate a Gaussian random measurement matrix and apply QR decomposition to obtain an orthogonalized measurement matrix.

\[
A \in \mathbb{R}^{M \times N}
\]

### 5. Compressive Sensing

Generate compressed measurements from the original image:

\[
y=Ax
\]

Where:
- `x` – Original image vector
- `A` – Measurement matrix
- `y` – Compressed measurements

### 6. Back-Projection

Apply the transpose of the measurement matrix to the compressed measurements.

\[
x_{\text{initial}}=A^Ty
\]

This produces an initial image estimate.

### 7. Residual Reconstruction Module

Pass the initial image estimate through the Residual Reconstruction Module.

The module consists of:
- Input convolution layer
- Two residual blocks
- Output convolution layer

It refines the initial estimate and generates a guidance image.

\[
\bar{x}=R(A^Ty)
\]

### 8. Forward Diffusion (Training)

Add Gaussian noise to the original image at randomly selected diffusion time steps.

\[
x_t=\sqrt{\bar{\alpha}_t}x_0+
\sqrt{1-\bar{\alpha}_t}\epsilon
\]

This generates noisy images for training the diffusion model.

### 9. Conditional U-Net

The Conditional U-Net receives three inputs:

- Noisy image (\(x_t\))
- Guidance image (\(\bar{x}\))
- Diffusion time step (\(t\))

It learns to predict the noise present in the image.

### 10. Noise Prediction and Model Training

The U-Net predicts the added noise and compares it with the actual Gaussian noise using Mean Squared Error (MSE).

\[
L(\theta)=
\mathbb{E}\left[
\|\epsilon-\epsilon_\theta(x_t,\bar{x},t)\|^2
\right]
\]

The optimizer updates the model parameters to minimize the loss. The Residual Reconstruction Module and diffusion network are trained jointly.

### 11. Reverse Diffusion (Inference)

The trained model reconstructs images through iterative reverse diffusion.

1. Generate compressed measurements from the test image.
2. Perform back-projection.
3. Generate the guidance image.
4. Initialize the reconstruction process with Gaussian noise.
5. Predict and remove noise iteratively using the Conditional U-Net.
6. Obtain the final reconstructed image.

\[
x_T \rightarrow x_{T-1} \rightarrow \cdots
\rightarrow x_1 \rightarrow x_0
\]

### 12. Reconstructed Image and Performance Evaluation

Compare the original images with the reconstructed images using the following metrics:

- Mean Squared Error (MSE)
- Normalized Mean Squared Error (NMSE)
- NMSE in decibels (dB)
- L2 Norm
- Squared Error Energy (E)
- Signal Energy (S)

Finally, visualize and save the original images, initial estimates, guidance images, reconstructed images, training loss graphs, and evaluation results.

## Overall Program Flowchart

```mermaid
flowchart TD
    A["1. Import Libraries"] --> B["2. Load Dataset"]
    B --> C["3. Image Preprocessing"]
    C --> D["4. Generate Measurement Matrix"]
    D --> E["5. Compressive Sensing: y = Ax"]
    E --> F["6. Back-Projection: Aᵀy"]
    F --> G["7. Residual Reconstruction Module"]
    G --> H["8. Forward Diffusion (Training)"]
    H --> I["9. Conditional U-Net"]
    I --> J["10. Noise Prediction and Model Training"]
    J --> K["11. Reverse Diffusion (Inference)"]
    K --> L["12. Reconstructed Image and Performance Evaluation"]
```

## Expected Outcome

The proposed system aims to reconstruct images from compressed measurements using conditional diffusion and residual learning.

The reconstruction performance is evaluated by comparing the original images with the generated images using quantitative metrics.

---

**Note:** Forward diffusion is used during training, whereas reverse diffusion is used during inference to reconstruct images from compressed measurements.


COMBINED test dataset 56mb =https://drive.google.com/file/d/1u-X-4rSOKJwEQqZ11AwGdZpjMWTjghmB/view?usp=sharing
COMBINED train daatset 360mb=https://drive.google.com/file/d/1PsviC1gI3dKUKNuDPY3P5rURnfIYKcMP/view?usp=sharing
