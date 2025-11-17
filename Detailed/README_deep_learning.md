# README: Deep Neural Network - Image Classification

This document provides a detailed explanation of the `deep_neural_network.ipynb` notebook.

## 1. Overview

This notebook provides an introduction to **Deep Learning** by building a neural network to solve a classic computer vision problem: classifying handwritten digits.

We use the **MNIST dataset**, which contains 70,000 grayscale images of digits from 0 to 9. The model is built using `TensorFlow`, a leading deep learning framework.

## 2. Prerequisites and Setup

Before running the notebook, ensure you have Python and the required libraries installed.

1.  **Install Python:** If you don't have Python, download it from [python.org](https://python.org/).
2.  **Install Libraries:** Open your terminal or command prompt and run the following command:
    ```bash
    pip install tensorflow matplotlib numpy jupyter
    ```
    *Note: TensorFlow is a large library. Installation may take a few minutes.*

## 3. How to Run the Notebook

1.  Navigate to the project directory in your terminal.
2.  Start the Jupyter Notebook server:
    ```bash
    jupyter notebook
    ```
3.  In your web browser, click on `deep_neural_network.ipynb` to open it.
4.  Run the cells sequentially by clicking the "Run" button or pressing `Shift + Enter`. The first time you run the code, TensorFlow will download the MNIST dataset. The model training step may also take a minute or two to complete.

## 4. Code Explanation

### Step 1: Import Libraries
- **`tensorflow`**: The core library for building and training the deep learning model.
- **`tensorflow.keras.models.Sequential`**: The model type we are using. A `Sequential` model is a linear stack of layers, which is perfect for a simple feedforward network.
- **`tensorflow.keras.layers`**: We import `Flatten` (to transform the image from a 2D grid to a 1D array) and `Dense` (a standard, fully-connected neural network layer).
- **`matplotlib.pyplot`**: Used to visualize the digit images.
- **`numpy`**: Used for numerical operations.

### Step 2: Load and Prepare the Data
- **Loading**: The MNIST dataset is conveniently included with Keras. `mnist.load_data()` downloads it and splits it into training images (`x_train`), training labels (`y_train`), testing images (`x_test`), and testing labels (`y_test`).
- **Preprocessing (Normalization)**: The images consist of pixels with values from 0 (black) to 255 (white). We **normalize** these values to a range between 0 and 1 by dividing them by 255.0. This is a critical preprocessing step in deep learning that helps the model train more efficiently and avoid numerical instability.

### Step 3: Explore the Data
- We use `matplotlib` to display the first 10 images from the training set along with their corresponding labels. This gives us a good sense of the data we are working with.

### Step 4: Build the Neural Network Model
- We define a `Sequential` model with three layers:
    1.  **`Flatten(input_shape=(28, 28))`**: This is the input layer. It takes the 28x28 pixel image and "unrolls" it into a single flat vector of 784 pixels (28 * 28 = 784).
    2.  **`Dense(128, activation='relu')`**: This is our first hidden layer. It's a fully-connected layer with 128 neurons. The `relu` (Rectified Linear Unit) activation function is a standard choice that helps the network learn non-linear patterns.
    3.  **`Dense(10, activation='softmax')`**: This is the output layer. It has 10 neurons, one for each possible digit (0 through 9). The `softmax` activation function converts the raw output values into probabilities, indicating the model's confidence for each digit. The digit with the highest probability is the model's prediction.

### Step 5: Compile the Model
- Before training, we configure the model for training using `model.compile()`:
    - **`optimizer='adam'`**: The Adam optimizer is an efficient and popular algorithm for updating the network's internal parameters during training.
    - **`loss='sparse_categorical_crossentropy'`**: The loss function measures how inaccurate the model is during training. We want to minimize this value. This specific loss function is used for multi-class classification problems where the labels are integers.
    - **`metrics=['accuracy']`**: We monitor the `accuracy` (the fraction of images that are correctly classified) during training.

### Step 6: Train the Model
- `model.fit()` starts the training process. The model iterates over the training data for a set number of `epochs`. An epoch is one complete pass through the entire training dataset.

### Step 7: Evaluate the Model
- Finally, `model.evaluate()` tests the trained model on the `x_test` and `y_test` data, which it has never seen before. This gives us a final measure of the model's performance and its ability to generalize. The resulting accuracy is printed.
