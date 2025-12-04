import numpy as np
from keras import Model
from keras.layers import Conv1D, Input, MaxPooling1D, Flatten, Dense, Bidirectional, LSTM
from keras.optimizers import Adam

from Sub_Functions.Evaluate import main_est_parameters


def CNN_BiLSTM(x_train, x_test, y_train, y_test, epochs):

    # Number of classes
    num_classes = len(np.unique(y_train))

    # Reshape input (samples, timesteps, channels)
    x_train = x_train.reshape(x_train.shape[0], x_train.shape[1], 1)
    x_test = x_test.reshape(x_test.shape[0], x_test.shape[1], 1)

    # Input layer
    inputs = Input(shape=(x_train.shape[1], 1))

    # CNN feature extraction
    x = Conv1D(filters=32, kernel_size=3, activation="relu", padding="same")(inputs)
    x = MaxPooling1D(pool_size=2)(x)

    x = Conv1D(filters=32, kernel_size=3, activation="relu", padding="same")(x)
    x = MaxPooling1D(pool_size=2)(x)

    # BiLSTM layer
    x = Bidirectional(LSTM(32, return_sequences=False))(x)

    # Dense layers
    x = Dense(32, activation="relu")(x)
    x = Dense(16, activation="relu")(x)

    # Output layer
    outputs = Dense(num_classes, activation="softmax")(x)

    # Build model
    model = Model(inputs, outputs)

    # Compile
    model.compile(optimizer=Adam(lr=0.001),
                  loss="sparse_categorical_crossentropy")

    # Train
    model.fit(x_train, y_train, batch_size=8, epochs=epochs, verbose=1)

    # Predict
    y_pred = model.predict(x_test)
    y_pred = np.argmax(y_pred, axis=1)

    # Evaluate
    metrics = main_est_parameters(y_test, y_pred)

    return metrics
