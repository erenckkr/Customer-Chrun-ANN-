import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from keras.models import Sequential
from keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, Activation
from keras.callbacks import TensorBoard
from sklearn.model_selection import train_test_split


pd.set_option('display.max_columns', None)
#EDA PART

df= pd.read_csv('customer_churn.csv')
df.drop('customerID', axis='columns', inplace=True)


df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df.dropna(subset=['TotalCharges'], inplace=True)


yes_no_columns = ['Partner','Dependents','PhoneService','MultipleLines','OnlineSecurity','OnlineBackup',
                  'DeviceProtection','TechSupport','StreamingTV','StreamingMovies','PaperlessBilling','Churn']
for col in yes_no_columns:
    df[col]=df[col].replace({'Yes': 1,'No': 0})

df['gender']=df['gender'].replace({'Female':1,'Male':0})
df['MultipleLines']=df['MultipleLines'].replace({'No phone service':0})
df['OnlineSecurity']=df['OnlineSecurity'].replace({'No internet service':0})
df['OnlineBackup']=df['OnlineBackup'].replace({'No internet service':0})
df['DeviceProtection']=df['DeviceProtection'].replace({'No internet service':0})
df['TechSupport']=df['TechSupport'].replace({'No internet service':0})
df['StreamingTV']=df['StreamingTV'].replace({'No internet service':0})
df['StreamingMovies']=df['StreamingMovies'].replace({'No internet service':0})


df2 = pd.get_dummies(data=df, columns=['InternetService','Contract','PaymentMethod'], drop_first=True)


cols_to_scale = ['tenure','MonthlyCharges','TotalCharges']

scaler = MinMaxScaler()
df2[cols_to_scale] = scaler.fit_transform(df2[cols_to_scale])

for column in df2:
    print(column,"=",df2[column].unique())

X = df2.drop(['Churn'], axis='columns')
y = df2['Churn']

X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=5)

model = Sequential()
model.add(Dense(23, activation='relu',input_shape=(23,)))
model.add(Dense(15, activation='relu'))
model.add(Dense(1, activation='sigmoid'))

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.fit(X_train, y_train, epochs=100, validation_split=0.1, batch_size=32)

model.evaluate(X_test, y_test)
yp = model.predict(X_test)

model.evaluate(X_test, y_test)