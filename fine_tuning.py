from saint_main import train_saint
from ARM_Net import train_arm_net
from pytorch_tabnet.tab_model import TabNetClassifier
from pytorch_tabnet.augmentations import ClassificationSMOTE
import pandas as pd
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, accuracy_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedShuffleSplit
import matplotlib.pyplot as plt


def params_tabnet(rng, default=False):

    n_steps = rng.integers(low=3, high=11)
    gamma = rng.uniform(low=1.0, high=2.0)
    n_independent = rng.integers(low=1, high=6)
    n_shared = rng.integers(low=1, high=6)

    if default:
        n_steps = 3
        gamma = 1.3
        n_independent = 2
        n_shared = 2

    return n_steps, gamma, n_independent, n_shared



if __name__ == "__main__":

    rng  = np.random.default_rng(seed=1111)

    data = pd.read_csv(r"data\data.csv")
    targets = data.iloc[:, -1]
    features = data.drop(data.columns[-1],axis=1)

    skf = StratifiedShuffleSplit(n_splits=1, train_size=0.5)

    for i, (train, test) in enumerate(skf.split(features, targets)):
        data.iloc[train].to_csv(f"data/splits/fold{i}train.csv")
        data.iloc[test].to_csv(f"data/splits/fold{i}test.csv")

    aug = ClassificationSMOTE(p=0.5)

    best = 0
    saving_path_name = f"./tabnet_model_best"
    
    for n in range(10):

        train_data_path = f"data/splits/fold{i}train.csv"
        test_data_path = f"data/splits/fold{i}test.csv"


        # preprocessing for tabnet
        train = pd.read_csv(train_data_path)
        test = pd.read_csv(test_data_path)
        y_train = train.iloc[:, -1].to_numpy()
        x_train = train.drop(train.columns[-1],axis=1).to_numpy()
        y_test = test.iloc[:, -1].to_numpy()
        x_test = test.drop(test.columns[-1],axis=1).to_numpy()

        if n == 0:
            n_steps, gamma, n_independent, n_shared = params_tabnet(rng, True)

        else:
            n_steps, gamma, n_independent, n_shared = params_tabnet(rng)

        clf = TabNetClassifier(       
            n_steps=n_steps,
            n_independent=n_independent,
            n_shared=n_shared,
            gamma=gamma,)  
        
        clf.fit(
          x_train, y_train,
          max_epochs=200,
          augmentations=aug
        )

        y_pred = clf.predict(x_test)

        balanced_acc = balanced_accuracy_score(y_test, y_pred)

        if balanced_acc > best:
            best = balanced_acc
            saving_path_name = f"./tabnet_model_best"
            saved_filepath = clf.save_model(saving_path_name)


    results = train_arm_net(train_data_dir=train_data_path, test_data_dir=test_data_path, repeat=1, max_epochs=200, num_samples=10, grid_search=True, seed=1111)



        