from saint_main import train_saint
from ARM_Net import train_arm_net
from pytorch_tabnet.tab_model import TabNetClassifier
from pytorch_tabnet.augmentations import ClassificationSMOTE
import pandas as pd
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, accuracy_score, balanced_accuracy_score
import matplotlib.pyplot as plt




if __name__ == "__main__":

    aug = ClassificationSMOTE(p=0.5)

    scores_table = pd.DataFrame(data=np.zeros((10, 6)),  columns=["tabnet_acc", "tabnet_bal_acc", "arm-net_acc", "arm-net_bal_acc", "saint_acc", "saint_bal_acc"])

    for n in range(10):
        train_data_path = rf"data\splits\fold{n}train.csv"
        test_data_path = rf"data\splits\fold{n}test.csv"


        # preprocessing for tabnet
        train = pd.read_csv(train_data_path)
        test = pd.read_csv(test_data_path)
        y_train = train.iloc[:, -1].to_numpy()
        x_train = train.drop(train.columns[-1],axis=1).to_numpy()
        y_test = test.iloc[:, -1].to_numpy()
        x_test = test.drop(test.columns[-1],axis=1).to_numpy()

        # tabnet fine tuned params 
        clf = TabNetClassifier(     
            gamma=1.38,  
            n_steps=3,
            n_independent=1,
            n_shared=2
            )  

        # tabnet training and eval
        clf.fit(
          x_train, y_train,
          max_epochs=200,
          augmentations=aug
        )

        y_pred = clf.predict(x_test)
        acc = accuracy_score(y_test, y_pred)
        balanced_acc = balanced_accuracy_score(y_test, y_pred)
        conf_mat = confusion_matrix(y_test, y_pred)

        
        scores_table.loc[n, "tabnet_acc"] = acc
        scores_table.loc[n, "tabnet_bal_acc"] = balanced_acc

        disp = ConfusionMatrixDisplay(confusion_matrix=conf_mat, display_labels= ['Dropout', 'Enrolled', 'Graduate'])

        fig, ax = plt.subplots()
        disp.plot(ax=ax, cmap=plt.cm.Blues)
        ax.set_title('Confusion Matrix')
        fig.savefig(f"Confusion_matrices/tabnet/tabnet_fold{n}")
        plt.close(fig)

        saving_path_name = f"tabnet_models/tabnet_model_fold_{n}"
        saved_filepath = clf.save_model(saving_path_name)

        # Arm-net training & eval
        results = train_arm_net(train_data_dir=train_data_path, test_data_dir=test_data_path, repeat=1, max_epochs=200, save_number=n)
        conf_mat = results["conf_matx"]

        
        scores_table.loc[n, "arm-net_acc"] = results["test_acc"]
        scores_table.loc[n, "arm-net_bal_acc"] = results["test_balanced_acc"]

        disp = ConfusionMatrixDisplay(confusion_matrix=conf_mat, display_labels= ['Dropout', 'Enrolled', 'Graduate'])
        fig, ax = plt.subplots()
        disp.plot(ax=ax, cmap=plt.cm.Blues)
        ax.set_title('Confusion Matrix')
        fig.savefig(f"Confusion_matrices/ARM-Net/ARM-Net_fold{n}")
        plt.close(fig)

        # Saint training & eval
        results, conf_mat = train_saint(data_path_train=train_data_path, data_path_test=test_data_path, epochs=200, model_name=f'saint_fold_{n}')

        scores_table.loc[n, "saint_acc"] = results["test_accuracy"]
        scores_table.loc[n, "saint_bal_acc"] = results["test_balanced_accuracy"]

        disp = ConfusionMatrixDisplay(confusion_matrix=conf_mat, display_labels= ['Dropout', 'Enrolled', 'Graduate'])
        fig, ax = plt.subplots()
        disp.plot(ax=ax, cmap=plt.cm.Blues)
        ax.set_title('Confusion Matrix')
        fig.savefig(f'Confusion_matrices/Saint/Saint_fold{n}')
        plt.close(fig)
        