import numpy as np
from collections import defaultdict
import math
def gaussian_naive_bayes(X_train: list, y_train: list, X_test: list) -> list:
    """
    Returns one predicted label for each test row.
    """
    X_train = np.array(X_train, dtype = np.float64)
    y_train = np.array(y_train, dtype = np.float64)
    X_test = np.array(X_test, dtype = np.float64)
    pr_cls = defaultdict(int)
    cls = np.unique(y_train)

    for i in range(len(y_train)):
        pr_cls[y_train[i]]+=1

    for i in pr_cls.keys():
        pr_cls[i] = pr_cls[i]/len(y_train)

    means = {}
    var = {}

    for c in cls:
        X_c = X_train[c==y_train]
        means[c] = np.mean(X_c,axis = 0)
        var[c] = np.var(X_c,axis = 0) + 1e-9

    ans = []
    for i in range(len(X_test)):
        calc ={}
        for c in cls:
            ln_calc = -0.5 * (np.log(2*math.pi*var[c])) - (((X_test[i]-means[c])**2)/(2*var[c]))
            calc[c] = np.log(pr_cls[c]) + np.sum(ln_calc)

        calc = sorted(calc.items(), key = lambda item:item[1], reverse = True)
        ans.append(calc[0][0])

    return ans
        

    

    

 
