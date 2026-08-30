import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

df=pd.read_csv("Churn_Modelling.csv");

df.drop(columns=["RowNumber","CustomerId","Surname"],inplace=True)
temp=pd.get_dummies(df,columns=['Geography','Gender'],drop_first=True)

A=temp.drop(columns=['Exited'])
B=temp['Exited']

x_train,x_test,y_train,y_test = train_test_split(A,B,test_size=0.2,random_state=1)

scaler=StandardScaler()
x_train_=scaler.fit_transform(x_train)
x_test_=scaler.transform(x_test)

import tensorflow
from tensorflow import keras
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Input

model=Sequential()
model.add(Input(shape=(11,)))
model.add(Dense(11, activation='relu'))
model.add(Dense(5, activation='relu'))
model.add(Dense(1, activation='sigmoid'))

model.compile(loss='binary_crossentropy',optimizer='Adam')
model.fit(x_train_,y_train,epochs=100)

#model.layers[0].get_weights()
#0.847
y_log=model.predict(x_test_)
y_pred=np.where(y_log>0.5,1,0)

from sklearn.metrics import accuracy_score
accuracy_score(y_test,y_pred)





