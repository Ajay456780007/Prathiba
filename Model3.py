import numpy as np
from keras import Model
from keras.layers import Conv1D, Input, MaxPooling1D, Flatten, Dense, Bidirectional, LSTM
from keras.optimizers import Adam
from sklearn.neighbors import KNeighborsClassifier

from Sub_Functions.Evaluate import main_est_parameters


def CNN_BiLSTM_KNN(x_train, x_test, y_train, y_test, epochs):

    # Reshape data (samples, timesteps, channels)
    x_train_r = x_train.reshape(x_train.shape[0], x_train.shape[1], 1)
    x_test_r  = x_test.reshape(x_test.shape[0], x_test.shape[1], 1)

    # Input layer
    inputs = Input(shape=(x_train_r.shape[1], 1))

    # CNN Layers
    x = Conv1D(filters=32, kernel_size=3, activation="relu", padding="same")(inputs)
    x = MaxPooling1D(pool_size=2)(x)

    x = Conv1D(filters=32, kernel_size=3, activation="relu", padding="same")(x)
    x = MaxPooling1D(pool_size=2)(x)

    # BiLSTM Layer
    x = Bidirectional(LSTM(32, return_sequences=False))(x)

    # Dense layers (feature learning)
    x = Dense(32, activation="relu")(x)
    x = Dense(16, activation="relu")(x)

    # Build feature extractor model
    feature_model = Model(inputs, x)

    # Compile for training (only used for backprop)
    feature_model.compile(optimizer=Adam(lr=0.001),
                          loss="mse")   # dummy loss, not used for classification

    # Train as autoencoder-like feature learner
    feature_model.fit(x_train_r, np.zeros((x_train_r.shape[0], 16)),
                      batch_size=8, epochs=epochs, verbose=1)

    # Extract features
    train_features = feature_model.predict(x_train_r)
    test_features  = feature_model.predict(x_test_r)

    # -----------------------------
    #   KNN CLASSIFIER
    # -----------------------------
    knn = KNeighborsClassifier(n_neighbors=3)
    knn.fit(train_features, y_train)

    # Predict
    y_pred = knn.predict(test_features)

    # Compute evaluation metrics
    metrics = main_est_parameters(y_test, y_pred)

    return metrics
