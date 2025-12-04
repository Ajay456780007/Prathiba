import numpy as np
from keras import Model
from keras.layers import Conv1D, Input, MaxPooling1D, Flatten, Dense, LSTM
from keras.optimizers import Adam
import lightgbm as lgb

from Sub_Functions.Evaluate import main_est_parameters


def CNN_LSTM_LGBM(x_train, x_test, y_train, y_test, epochs):

    # Reshape input for CNN/LSTM
    x_train_r = x_train.reshape(x_train.shape[0], x_train.shape[1], 1)
    x_test_r  = x_test.reshape(x_test.shape[0], x_test.shape[1], 1)

    # Input layer
    inputs = Input(shape=(x_train_r.shape[1], 1))

    # CNN layers
    x = Conv1D(filters=32, kernel_size=3, padding="same", activation='relu')(inputs)
    x = MaxPooling1D(pool_size=2)(x)

    x = Conv1D(filters=32, kernel_size=3, padding="same", activation='relu')(x)
    x = MaxPooling1D(pool_size=2)(x)

    # LSTM layer
    x = LSTM(32, return_sequences=False)(x)

    # Dense layers → deep features
    x = Dense(32, activation="relu")(x)
    x = Dense(16, activation="relu")(x)

    # Build model (feature extractor)
    feature_model = Model(inputs, x)

    # Compile (dummy loss, used just for backprop training)
    feature_model.compile(optimizer=Adam(lr=0.001), loss="mse")

    # Train feature extractor
    feature_model.fit(x_train_r, np.zeros((x_train_r.shape[0], 16)),
                      epochs=epochs, batch_size=8, verbose=1)

    # Extract deep features for LightGBM
    train_features = feature_model.predict(x_train_r)
    test_features  = feature_model.predict(x_test_r)

    # -----------------------
    # LightGBM CLASSIFIER
    # -----------------------
    lgb_model = lgb.LGBMClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=-1,
        num_leaves=31,
        boosting_type='gbdt'
    )

    # Train LightGBM on learned features
    lgb_model.fit(train_features, y_train)

    # Predict
    y_pred = lgb_model.predict(test_features)

    # Evaluate
    metrics = main_est_parameters(y_test, y_pred)

    return metrics
