import pandas as pd 

import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("IMDB-Movie-Data.csv")

print("First 5 rows of dataset:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nDataset Columns:")
print(df.columns)

print("\nDataset types:")
print(df.dtypes)

print("\nChecking missing values:")
print(df.isnull().sum())

df = df.drop(columns=['Title', 'Description', 'Director', 'Actors'])
df = df.dropna(subset=["Revenue (Millions)", "Metascore"])

print("\nMissing values after cleaning:")
print(df.isnull().sum())

print("\nNew dataset shape after cleaning:")
print(df.shape)


df["label"] = df["Rating"].apply(lambda x: 1 if x >= 7 else 0)

print("\nSample of Rating and Label:")
print(df[["Rating", "label"]].head(10))

features = ["Runtime (Minutes)", "Votes", "Revenue (Millions)", "Metascore"]

x = df[features]
y = df["label"]

print("\nSample of input features(x):")
print(x.head())
print("\n Sample of target labels(y):")
print(y.head())

plt.figure()
plt.plot(df["Votes"], df["Rating"])
plt.title("Rating vs Votes")
plt.xlabel("Votes")
plt.ylabel("Rating")
plt.savefig("rating_vs_votes.png")  # saves graph as file
plt.close()  # close the figure to continue

plt.figure()
plt.plot(df["Revenue (Millions)"], df["Rating"])
plt.title("Rating vs Revenue")
plt.xlabel("Revenue")
plt.ylabel("Rating")
plt.savefig("rating_vs_revenue.png")
plt.close()

plt.figure()
plt.plot(df["Runtime (Minutes)"], df["Rating"])
plt.title("Rating vs Runtime")
plt.xlabel("Runtime")
plt.ylabel("Rating")
plt.savefig("rating_vs_runtime.png")
plt.close()

from sklearn.model_selection import train_test_split

# Split data into training and testing sets
# X = features, y = target
X_train, X_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)

# Check shapes
print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)
print("y_train shape:", y_train.shape)
print("y_test shape:", y_test.shape)

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# Create the Logistic Regression model
model = LogisticRegression()

# Train the model on training data
model.fit(X_train, y_train)

# Make predictions on test data
y_pred = model.predict(X_test)

#  Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy of the model:", round(accuracy*100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

coefficients = pd.DataFrame({
    "Feature": X_train.columns,
    "Coefficient": model.coef_[0]
})

print(coefficients)
