import numpy as np
from keras import Model
from keras.layers import Conv1D, Input, MaxPooling1D, Flatten, Dense
from keras.optimizers import Adam

from Sub_Functions.Evaluate import main_est_parameters


def CNN_1(x_train, x_test, y_train, y_test, epochs):

    # Number of classes from labels
    num_classes = len(np.unique(y_train))

    # Reshape input as (samples, time_steps, channels)
    x_train = x_train.reshape(x_train.shape[0], x_train.shape[1], 1)
    x_test = x_test.reshape(x_test.shape[0], x_test.shape[1], 1)

    # Input Layer
    inputs = Input(shape=(x_train.shape[1], 1))

    # Conv Layers
    x1 = Conv1D(filters=32, kernel_size=3, padding="same", activation='relu')(inputs)
    x1 = MaxPooling1D(pool_size=2)(x1)

    x1 = Conv1D(filters=32, kernel_size=3, padding="same", activation="relu")(x1)
    x1 = MaxPooling1D(pool_size=2)(x1)

    # Flatten
    x1 = Flatten()(x1)

    # Dense Layers
    x1 = Dense(units=32, activation="relu")(x1)
    x1 = Dense(units=16, activation="relu")(x1)

    # Output Layer
    x1 = Dense(units=num_classes, activation="softmax")(x1)

    # Build Model
    model = Model(inputs, x1)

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
