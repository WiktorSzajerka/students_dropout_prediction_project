import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import LabelEncoder

data = pd.read_csv(r"data\data.csv")
targets = data.iloc[:, -1]
l_enc = LabelEncoder() 
enc_targets = l_enc.fit_transform(targets)
print("[0, 1, 2] -> ", l_enc.inverse_transform([0, 1, 2]))
features = data.drop(data.columns[-1],axis=1)

skf = RepeatedStratifiedKFold(n_splits=2, n_repeats=5, random_state=12)

for i, (train, test) in enumerate(skf.split(features, enc_targets)):
    data.iloc[train].to_csv(f"data/splits/fold{i}train.csv")
    data.iloc[test].to_csv(f"data/splits/fold{i}test.csv")
    