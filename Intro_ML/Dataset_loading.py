import numpy as np, pandas as pd
from sklearn.datasets import load_iris
iris = load_iris(as_frame=True)
X, y = iris.data, iris.target
print(X.shape, y.shape) # (150, 4) (150,)
print(X.dtypes) # all float64
print(X.describe().T[["mean", "std", "min", "max"]])
print(y.value_counts()) # 50 per class



