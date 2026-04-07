import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor
from sklearn import metrics
import xgboost as xgb
import numpy as np
import pandas as pd
calories = pd.read_csv("")
exercise_data = pd.read_csv("/content/exercise.csv")
calories_data = pd.concat([exercise_data, calories['Calories']], axis = 1)
calories_data.head()
calories_data.info()
calories_data.isnull().sum()
calories_data.describe()
sns.set()
sns.displot(calories_data['Age'])
sns.displot(calories_data['Height'])
sns.displot(calories_data['Weight'])
#constructing a heatmap to understand the correlation
# First, identify and exclude non-numeric columns
numeric_columns = calories_data.select_dtypes(include=['float64', 'int64'])

# Then calculate correlation only on numeric columns
correlation = numeric_columns.corr()

# Alternatively, if you want to include the gender column as a numeric value:
# calories_data_encoded = calories_data.copy()
# calories_data_encoded['gender'] = calories_data_encoded['gender'].map({'male': 0, 'female': 1})
# correlation = calories_data_encoded.corr()
plt.figure(figsize=(10,10))
sns.heatmap(correlation, cbar=True, square=True, fmt='.1f', annot=True, annot_kws={'size': 8}, cmap='Blues')
#converting the text data into numeric value


calories_data.replace({"Gender":{'male':0, 'femle':1}},inplace=True)
#sperating feature and target

X = calories_data.drop(columns=['User_ID','Calories'],axis=1)
Y = calories_data['Calories']
print(X)
print(Y)
#splitting the data into training data and test data

X_train, X_test, Y_train,Y_test = train_test_split(X,Y, test_size=0.2, random_state=2)
print (X.shape, X_train.shape, X_test.shape)
#XGBoost Regressor #loadng model

model= XGBRegressor()
model = XGBRegressor()

# Before fitting the model, ensure 'Gender' column is numerical.
# The previous replace operation in cell IGnaDCLqBZl8 had a typo ('femle' instead of 'female'),
# so 'female' values are still present as strings.
# We need to convert 'female' to 1 for both X_train and X_test.

# Create copies to avoid SettingWithCopyWarning
X_train_processed = X_train.copy()
X_test_processed = X_test.copy()

X_train_processed['Gender'].replace({'female': 1}, inplace=True)
X_test_processed['Gender'].replace({'female': 1}, inplace=True)

model.fit(X_train_processed, Y_train)
test_data_prediction = model.predict(X_test_processed)
print(test_data_prediction)
mae = metrics.mean_absolute_error(Y_test, test_data_prediction)
print("The Mean Absolute Error is: ", mae)
import pickle

# Save the trained model to a .pkl file
filename = 'model.pkl'
pickle.dump(model, open(filename, 'wb'))

print("Model successfully saved as {filename}")
