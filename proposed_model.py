import os
import numpy as np
import random
from keras import Input, models, Model
from keras.layers import LSTM, Dense, Reshape, Dropout, Lambda
from keras.models import Sequential
from keras.utils import plot_model, to_categorical
from keras.optimizers import Adam
from sklearn.metrics import accuracy_score
from termcolor import colored
import tensorflow as tf
from dbn.tensorflow import SupervisedDBNRegression
from mealpy.swarm_based.GWO import BaseGWO as GWO
from Sub_Functions.Evaluate import main_est_parameters
from mealpy import FloatVar
from mealpy.swarm_based.DEO import OriginalDEO as DEO


class optimization:
    def __init__(self, model, x_test, y_test):
        self.model = model
        self.x_test = x_test
        self.y_test = y_test

    def _find_target_index(self, weights_list):
        for i, w in enumerate(weights_list):
            if np.ndim(w) == 2:
                return i
        return None

    def fitness_function1(self, solution):
        weights_to_train = self.model.get_weights()
        target_idx = self._find_target_index(weights_to_train)
        if target_idx is None:
            raise RuntimeError("No 2D weight matrix found in model.get_weights()")
        weight_list = weights_to_train[target_idx]

        sol = np.array(solution)
        if np.ndim(weight_list) == 1:
            weights = sol.flatten()
            if weights.size < weight_list.size:
                padded = np.zeros(weight_list.size)
                padded[:weights.size] = weights
                weights = padded
            else:
                weights = weights[:weight_list.size]
        else:
            try:
                weights = sol.reshape(weight_list.shape)
            except Exception:
                flat = sol.flatten()
                if flat.size < weight_list.size:
                    padded = np.zeros(weight_list.size)
                    padded[:flat.size] = flat
                    flat = padded
                flat = flat[:weight_list.size]
                weights = flat.reshape(weight_list.shape)

        weights_to_train[target_idx] = weights
        self.model.set_weights(weights_to_train)

        preds = self.model.predict(self.x_test)

        if self.y_test.ndim > 1 and self.y_test.shape[1] > 1:
            y_true = np.argmax(self.y_test, axis=1)
        else:
            y_true = self.y_test

        if preds.ndim > 1 and preds.shape[1] > 1:
            y_pred = np.argmax(preds, axis=1)
        else:
            y_pred = np.rint(preds).astype(int).flatten()

        acc = accuracy_score(y_true, y_pred)
        return acc

    def optimization(self, c_weights, opt):
        flat_min = float(np.min(c_weights))
        flat_max = float(np.max(c_weights))

        problem_dict1 = {
            "bounds": FloatVar(lb=(flat_min,) * c_weights.size,
                               ub=(flat_max,) * c_weights.size,
                               name="delta"),
            "minmax": "min",
            "obj_func": self.fitness_function1,
            "log_to": None,
            "save_population": False,
            "Curr_Weight": c_weights,
            "Model_trained_Partial": self.model,
            "test_loader": self.x_test,
            "tst_lab": self.y_test,
        }
        if opt == 1:
            model = GWO(problem_dict1, epoch=50, pop_size=50)
            best_solution, best_fitness = model.solve()
        elif opt == 2:
            model = DEO(epoch=50, pop_size=100)
            best_solution, best_fitness = model.solve()
        else:
            model = GWO(problem_dict1, epoch=50, pop_size=50)
            best_solution, best_fitness = model.solve()

        return best_solution

    def main_update_hyperparameters(self, option):
        weights_to_train = self.model.get_weights()

        target_idx = None
        for i, w in enumerate(weights_to_train):
            if np.ndim(w) == 2:
                target_idx = i
                break

        if target_idx is None:
            raise RuntimeError("No 2D weight matrix found in model.get_weights()")

        to_op_1 = np.array(weights_to_train[target_idx])
        sh_to_op_1 = to_op_1.copy()

        weights_flat_solution = self.optimization(sh_to_op_1, option)
        weights_flat_solution = np.array(weights_flat_solution)

        if weights_flat_solution.size == to_op_1.size:
            to_opt_new = weights_flat_solution.reshape(to_op_1.shape)
        else:
            if weights_flat_solution.size < to_op_1.size:
                padded = np.zeros(to_op_1.size)
                padded[:weights_flat_solution.size] = weights_flat_solution
                to_opt_new = padded.reshape(to_op_1.shape)
            else:
                to_opt_new = weights_flat_solution[:to_op_1.size].reshape(to_op_1.shape)

        weights_to_train[target_idx] = to_opt_new
        self.model.set_weights(weights_to_train)
        return self.model


def Build_model(x_test, y_test, input_shape, num_classes, opt):

    dbn_input_dim = int(np.prod(input_shape))
    timesteps = 1

    dbn = SupervisedDBNRegression(
        hidden_layers_structure=[256, 128],
        learning_rate_rbm=0.01,
        learning_rate=0.01,
        n_epochs_rbm=10,
        n_iter_backprop=10,
        batch_size=12,
        activation_function='relu',
        dropout_p=0.1
    )

    inputs = Input(shape=(dbn_input_dim,))
    flat = Reshape((dbn_input_dim,))(inputs)

    dbn_output_dim = 128

    def dbn_forward(x):
        try:
            x_np = x.numpy()
        except:
            try:
                x_np = x.eval()
            except:
                x_np = np.array(x)
        out = dbn.transform(x_np)
        return out.astype(np.float32)

    def dbn_lambda(x):
        out = tf.py_function(func=dbn_forward, inp=[x], Tout=tf.float32)
        out.set_shape([None, dbn_output_dim])
        return out

    DBN_features = Lambda(dbn_lambda, name="dbn_transform")(flat)
    mapped = Dense(timesteps * 32, activation="relu")(DBN_features)
    seq = Reshape((timesteps, 32))(mapped)

    x = LSTM(64, return_sequences=True)(seq)
    x = LSTM(64, return_sequences=True)(x)
    x = LSTM(64, return_sequences=False)(x)

    out = Dense(32, activation="relu")(x)
    out = Dropout(0.1)(out)
    out = Dense(16, activation="relu")(out)
    output = Dense(num_classes, activation="softmax")(out)

    model = Model(inputs=inputs, outputs=output)
    if opt == 0:
        return model
    else:
        if opt == 1:
            op = optimization(model, x_test, y_test)
            return op.main_update_hyperparameters(opt)
        elif opt == 2:
            op = optimization(model, x_test, y_test)
            return op.main_update_hyperparameters(opt)
        elif opt == 3:
            return model
        else:
            return model


def proposed_model(x_train, x_test, y_train, y_test, train_percent, DB, opt, epochs_list=None):
    if epochs_list is None:
        epochs_list = [1, 200, 300, 400, 500]

    input_shape = x_train.shape[1:]
    num_classes = len(np.unique(y_train))

    y_train_cat = to_categorical(y_train, num_classes)
    y_test_cat = to_categorical(y_test, num_classes)

    model = Build_model(x_test, y_test, input_shape, num_classes, opt)
    model.compile(optimizer=Adam(learning_rate=0.001),
                  loss='categorical_crossentropy', metrics=['accuracy'])

    opt_names = {0: 'NoOpt', 1: 'GWO', 2: 'DEO', 3: 'Hybrid'}
    opt_name = opt_names.get(opt, 'NoOpt')

    checkpoint_dir = f"Checkpoint/{DB}/{opt_name}/TP_{int(train_percent * 100)}"
    metric_path = f"Analysis/Performance_Analysis/{opt_name}/{DB}/"
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(metric_path, exist_ok=True)
    os.makedirs("Architectures/", exist_ok=True)
    os.makedirs("Saved_model/", exist_ok=True)

    prev_epoch = 0
    for ep in reversed(epochs_list):
        checkpoint_path = os.path.join(checkpoint_dir, f"model_epoch_{ep}.weights.h5")
        metrics_file = os.path.join(metric_path, f"metrics_{train_percent}percent_epoch{ep}.npy")
        if os.path.exists(checkpoint_path) and os.path.exists(metrics_file):
            model.load_weights(checkpoint_path)
            prev_epoch = ep
            break

    metrics_all = {}

    for end_epoch in epochs_list:
        if end_epoch <= prev_epoch:
            continue

        checkpoint_path = os.path.join(checkpoint_dir, f"model_epoch_{end_epoch}.weights.h5")
        metrics_file = os.path.join(metric_path, f"metrics_{train_percent}percent_epoch{end_epoch}.npy")

        try:
            model.fit(x_train, y_train_cat,
                      epochs=end_epoch,
                      initial_epoch=prev_epoch,
                      batch_size=8,
                      validation_split=0.2,
                      verbose=2)

            plot_model(model, to_file="Architectures/model_architecture.png", show_shapes=True, show_layer_names=True)

            model.save(f"Saved_model/{DB}_model.h5")
            model.save_weights(checkpoint_path)

            preds = model.predict(x_test)
            y_pred = np.argmax(preds, axis=1)
            y_test_labels = np.argmax(y_test_cat, axis=1)
            metrics = main_est_parameters(y_test_labels, y_pred)

            metrics_all[f"epoch_{end_epoch}"] = metrics
            np.save(metrics_file, metrics)

            prev_epoch = end_epoch

            model.save(f"Saved_model/{DB}_model.keras")

        except KeyboardInterrupt:
            raise

    return metrics_all
