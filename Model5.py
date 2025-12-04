import numpy as np
from keras import Model
from keras.layers import Input, Bidirectional, LSTM, Dense
from keras.optimizers import Adam

from Sub_Functions.Evaluate import main_est_parameters


def BiLSTM_LSTM_ANN(x_train, x_test, y_train, y_test, epochs):

    # Number of classes
    num_classes = len(np.unique(y_train))

    # Reshape for sequence model: (samples, timesteps, channels)
    x_train_r = x_train.reshape(x_train.shape[0], x_train.shape[1], 1)
    x_test_r  = x_test.reshape(x_test.shape[0], x_test.shape[1], 1)

    # Input layer
    inputs = Input(shape=(x_train_r.shape[1], 1))

    # ---------------------------
    # BiLSTM Layer (first level)
    # ---------------------------
    x = Bidirectional(LSTM(64, return_sequences=True))(inputs)

    # ---------------------------
    # LSTM Layer (second level)
    # ---------------------------
    x = LSTM(32, return_sequences=False)(x)

    # ---------------------------
    # ANN Classifier
    # ---------------------------
    x = Dense(32, activation="relu")(x)
    x = Dense(16, activation="relu")(x)

    output = Dense(num_classes, activation="softmax")(x)

    # Build model
    model = Model(inputs, output)

    # Compile
    model.compile(optimizer=Adam(lr=0.001),
                  loss="sparse_categorical_crossentropy")

    # Train
    model.fit(x_train_r, y_train, batch_size=8, epochs=epochs, verbose=1)

    # Predict
    y_pred = model.predict(x_test_r)
    y_pred = np.argmax(y_pred, axis=1)

    # Evaluate
    metrics = main_est_parameters(y_test, y_pred)

    return metrics
