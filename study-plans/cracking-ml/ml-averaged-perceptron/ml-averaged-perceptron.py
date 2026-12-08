import numpy as np

def averaged_perceptron(X: list, y: list, lr: float, epochs: int) -> dict:
    """
    Returns a dictionary: weights (float list), bias (float), predictions (integer list).
    """
    X = np.array(X,dtype = np.float64)
    y = np.array(y, dtype = int)
    w = np.zeros((X.shape[1],),dtype= np.float64)
    b = 0
    uw = np.zeros((X.shape[1],),dtype= np.float64)
    ub = 0 
    #c = 0
    #predictions = []
    for i in range(epochs):
        for j in range(len(X)):
            #c = c+1
            pred = np.dot(X[j].T, w) + b 
            #predictions.append(pred)
            if(y[j]*pred<=0):
                
    
                w = w + (lr*y[j]*X[j])
                b = b + (lr*y[j])
    
                #c = 0
            
            uw = uw + w
            ub = ub + b
        
    w = uw / (epochs*len(X))
    b = ub / (epochs * len(X))
    pred = X@w + b 
    pred = np.where(pred<0, -1,1).tolist()
    print(pred)
    return {"bias":b, "predictions":pred, "weights":w}  