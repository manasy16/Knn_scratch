import numpy as np
import pandas as pd
from KNearestNeighbors import KNearestNeighbors


data = pd.read_csv("Social_Network_Ads.csv")
X = data.iloc[:,2:4]
y= data.iloc[:,-1]


from sklearn.model_selection import train_test_split
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2)

#there is vry large diffrence btwn age and asalary so standard it
from sklearn.preprocessing import StandardScaler
scaler= StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test =scaler.transform(X_test)


knn= KNearestNeighbors(k=3)
knn.fit(X_train,y_train)
knn.predict(np.array([35,22000]).reshape(1,2))
