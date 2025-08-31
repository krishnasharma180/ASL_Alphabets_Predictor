import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from  sklearn.preprocessing import StandardScaler
from  imblearn.over_sampling import RandomOverSampler,SMOTE
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# getting csv file 
dataset_path=r"C:\Users\Krishna\Desktop\ASL_Alphabet_Predictor\landmarks.csv"
dataset=pd.read_csv(dataset_path)

# visualizing the raw distribution

sns.histplot(data=dataset,x='label')
plt.show()

x=dataset.drop('label',axis=1)
y=dataset['label']

# Performing oversampling

s=SMOTE()
x_res,y_res=s.fit_resample(x,y)

# Visualizing the balanced distributuion
sns.histplot(y_res)
plt.show()

# Scaling the data

ss=StandardScaler()
x_res=ss.fit_transform(x_res)

x_train,x_test,y_train,y_test=train_test_split(x_res,y_res,test_size=0.2,random_state=42)

# Training the model

res=RandomForestClassifier(n_estimators=200,random_state=42)
res.fit(x_train,y_train)
print(res.score(x_test,y_test))

joblib.dump(ss,'scaler.pkl')
joblib.dump(res,'asl_model.pkl')
print("Model saved")
