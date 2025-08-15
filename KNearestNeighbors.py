import operator
from collections import Counter
import numpy as np

class KNearestNeighbors:
    def __init__(self,k):
        self.k=k
    def fit(self,X_train,y_train):
        self.X_train=np.array(X_train)
        self.y_train=np.array(y_train )  #KNN is lazy trainer it just store the values so we also stored

    def predict(self,X_test):
        distance={}
        counter=0
        for i in self.X_train:
            distance[counter] =  ((X_test[0][0]-i[0])**2 + (X_test[0][1]-i[1])**2)**0.5
            counter+=1
        distance = sorted(distance.items(),key= lambda items:items[1])
        return self.classify(distance=distance[:self.k])
    
    def classify(self,distance):
        label = []
        for i in distance:
            label.append(self.y_train[i[0]])
        most_common =  Counter(label).most_common()[0][0]
        return most_common


