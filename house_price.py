import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Load dataset
data = pd.read_csv('data.csv')

# Features and target
X = data[['area']]
y = data['price']

# Model
model = LinearRegression()
model.fit(X, y)

# Prediction
predicted_price = model.predict([[2000]])
print("Predicted price for 2000 sq ft:", predicted_price[0])

# Plot
plt.scatter(X, y, color='blue')
plt.plot(X, model.predict(X), color='red')
plt.xlabel('Area')
plt.ylabel('Price')
plt.title('House Price Prediction')
plt.savefig('images/graph.png')
plt.show()