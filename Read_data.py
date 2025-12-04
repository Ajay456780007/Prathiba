import os
import pickle

import numpy as np
import pandas as pd
# import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder, StandardScaler
from termcolor import cprint

# imbalanced_learn_master/imblearn/over_sampling/_smote/cluster.py

from imbalanced_learn_master.imblearn.over_sampling._smote.cluster import KMeansSMOTE


def Read_data(DB):
    if DB == "KDD99":
        cprint(F"Processing {DB} Dataset..", color="white", on_color="on_magenta")
        # Reding the dataset
        data = pd.read_csv("Dataset/KDD99/kddcup99_csv.csv")
        # dropping the duplicate columns from the data
        data = data.drop_duplicates()
        # selecting the columns with strings and to apply the label encoder
        object_columns = data.select_dtypes(
            include=["object"]).columns.tolist()

        # if 'label' in object_columns:
        #     object_columns.remove('label')

        # store the label encoder here
        label_encoders = {}
        cprint(f"Applying Label encoder for the {DB} Dataset", color="green")
        # iterting over the object columns and applying the label encoding
        for col in object_columns:
            le = LabelEncoder()
            data[col] = le.fit_transform(data[col].astype(str))
            label_encoders[col] = le
        cprint(f"Label Encoding completed for {DB} dataset", color="blue")
        label_columns = ['label']

        # finding the numeric columns
        numeric_columns = [col for col in data.select_dtypes(include=["int32", "int64", "float64"]).columns if
                           col not in label_columns]

        cprint("Normalizing the data..", color="green")
        scaler = StandardScaler()  # applying standard scalar
        data[numeric_columns] = scaler.fit_transform(data[numeric_columns])

        with open(f"Encoders/{DB}_standard_scaler.pkl", "wb") as f:
            pickle.dump(scaler, f)  # saving scalar in pickle format
        cprint("Normalization Completed", color="magenta")
        # making the data to a list
        label = data["label"].tolist()
        # classifying the data as normal and abnormal
        lab = []
        for d in label:
            if d == 11:
                lab.append(0)
            else:
                lab.append(1)
        # making the label as array as it need to be passed into the smote
        lab = np.array(lab)
        # Creating instance for the smote
        cprint("Applying Hybrid Distance smote....", color="white", on_color="on_green")
        Smote = KMeansSMOTE()
        # Applying the smote to the data
        X_res, Y_res = Smote.fit_resample(data, lab)
        # creating the directory if not exist already
        os.makedirs(f"data_loader/{DB}/", exist_ok=True)
        # saving the features
        np.save(f"data_loader/{DB}/features.npy", X_res)
        # saving the labels
        np.save(f"data_loader/{DB}/labels.npy", Y_res)

        cprint(f"Successfully saved the features and labels for {DB} Dataset...", color="white", on_color="on_blue")

    if DB == "UNSW_NB15":

        cprint(F"Processing {DB} Dataset..", color="white", on_color="on_magenta")
        # Reading the data
        features = pd.read_csv("Dataset/UNSW-NB15/NUSW-NB15_features.csv", encoding="ISO-8859-1")

        column_names = features["Name"].tolist()
        data1 = pd.read_csv("Dataset/UNSW-NB15/UNSW-NB15_1.csv")
        data2 = pd.read_csv("Dataset/UNSW-NB15/UNSW-NB15_2.csv")
        data3 = pd.read_csv("Dataset/UNSW-NB15/UNSW-NB15_3.csv")
        data4 = pd.read_csv("Dataset/UNSW-NB15/UNSW-NB15_4.csv")
        # Concating the all the data row wise
        data = pd.concat([data1, data2, data3, data4], axis=0)
        # applying the column names for the data
        data.columns = column_names
        # dropping the unnecessary columns
        data.drop(columns=["ct_flw_http_mthd", "is_ftp_login", "srcip", "attack_cat"], inplace=True)
        # selecting the columns with strings and to apply the label encoder
        object_columns = data.select_dtypes(
            include=["object"]).columns.tolist()  # finding object columns to apply label encoder
        if 'attack_cat' in object_columns:
            object_columns.remove('attack_cat')
        # store the label encoder here
        cprint(f"Applying Label encoder for the {DB} Dataset", color="green")
        label_encoders = {}
        # iterating over the object columns and applying the label encoding
        for col in object_columns:
            le = LabelEncoder()
            data[col] = le.fit_transform(data[col].astype(str))
            label_encoders[col] = le

        os.makedirs("Encoders/", exist_ok=True)
        with open(f"Encoders/{DB}_label_encoders.pkl", "wb") as f:
            pickle.dump(label_encoders, f)
        cprint(f"Label Encoding completed for {DB} dataset", color="blue")

        label_columns = ['Label', 'attack_cat']
        # finding the numeric columns
        numeric_columns = [col for col in data.select_dtypes(include=["int32", "int64", "float64"]).columns if
                           col not in label_columns]

        scaler = StandardScaler()  # applying standard scalar
        data[numeric_columns] = scaler.fit_transform(data[numeric_columns])

        with open(f"Dataset/Encoders/{DB}_standard_scaler.pkl", "wb") as f:
            pickle.dump(scaler, f)  # saving scalar in pickle format
        cprint("Normalization Completed......", color="magenta")

        lab = np.array(data["label"].tolist())
        # Creating instance for the smote
        cprint("Applying Hybrid Distance smote....", color="white", on_color="on_green")
        Smote = KMeansSMOTE()
        # Applying the smote to the data
        X_res, Y_res = Smote.fit_resample(data, lab)
        # creating the directory if not exist already
        os.makedirs(f"data_loader/{DB}/", exist_ok=True)
        # saving the features
        np.save(f"data_loader/{DB}/features.npy", X_res)
        # saving the labels
        np.save(f"data_loader/{DB}/labels.npy", Y_res)

        cprint(f"Successfully saved the features and labels for {DB} Dataset...", color="white", on_color="on_blue")
