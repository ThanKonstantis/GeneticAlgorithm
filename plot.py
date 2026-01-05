import matplotlib
matplotlib.use("QtAgg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

DATA = pd.read_csv("results/original.txt")
DATA2 = pd.read_csv("results/hat_999.txt")

XY = np.vstack((DATA.x.to_numpy(),DATA.y.to_numpy()))
F = DATA.F.to_numpy()


ax = plt.axes(projection='3d')

print(F)
ax.scatter(XY[0,:],XY[1,:],F)

ax.scatter(XY[0,:],XY[1,:],DATA2.F.to_numpy())
plt.show()