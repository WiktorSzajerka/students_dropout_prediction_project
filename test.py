import pandas as pd
import numpy as np

scores_table = pd.DataFrame(data=np.zeros((10, 6)),  columns=["tabnet_acc", "tabnet_bal_acc", "arm-net_acc", "arm-net_bal_acc", "saint_acc", "saint_bal_acc"])

scores_table.loc[1, "tabnet_acc"] = 11

print(scores_table)
