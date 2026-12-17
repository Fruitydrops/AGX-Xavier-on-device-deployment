import numpy as np
floor=10**(-55/20)
def quiet(x):
    p=np.mean(x*x)
    return p<floor**2 or (p<(4*floor)**2 and np.mean((x[1:]-.97*x[:-1])**2)<(floor/6)**2)
