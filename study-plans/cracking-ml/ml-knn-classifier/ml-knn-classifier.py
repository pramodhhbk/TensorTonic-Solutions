import numpy as np
from collections import defaultdict

def knn_classifier(X_train: list, y_train: list, X_test: list, k: int) -> list:
    """
    Returns one predicted label for each test row.
    """
    X_train = np.array(X_train , dtype=np.float64)
    X_test = np.array(X_test, dtype = np.float64)
    y_train = np.array(y_train, dtype = np.float64)
    ans = []
    for i in range(X_test.shape[0]):
        dic = {}
        for j in range(X_train.shape[0]):
            euc = np.linalg.norm(X_test[i] - X_train[j])
            dic[j] = euc

        dic = dict(sorted(dic.items(),key= lambda item:item[1]))
        top_k = list(dic.keys())[:k]
        #print(f"Actual Dict : {dic}")
        #print(f"The top k: {top_k}")
        counts = defaultdict(int)
        for num in top_k:
            counts[y_train[num]]+=1

        #print(f"Now the actual counts:{counts}")

        sorted_votes = sorted(counts.items(), key= lambda item: (-item[1],item[0]))

        ans.append(sorted_votes[0][0])
    return ans

        
        
        
        
        
