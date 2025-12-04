import numpy as np
import os

def DATA(DB):
    a = np.random.rand(1000, 42)
    b = np.random.randint(0, 1, size=(1000,))

    os.makedirs(f"data_loader/{DB}/",exist_ok=True)
    np.save(f"data_loader/{DB}/features.npy", a)
    np.save(f"data_loader/{DB}/labels.npy", b)

DATA("KDD99")
DATA("UNSW_NB15")

# print(a.shape)
# print((b.shape))
