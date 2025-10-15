import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

# Load data
train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')

# Select features: Bedrooms, Bathrooms, and Square Footage (GrLivArea)
features = ['BedroomAbvGr', 'FullBath', 'HalfBath', 'GrLivArea']
target = 'SalePrice'

# Fill missing values with median
train = train.fillna(train.median(numeric_only=True))
test = test.fillna(test.median(numeric_only=True))

# Create total bathrooms
train['TotalBath'] = train['FullBath'] + 0.5 * train['HalfBath']
test['TotalBath'] = test['FullBath'] + 0.5 * test['HalfBath']

# Use BedroomAbvGr, TotalBath, and GrLivArea
X = train[['BedroomAbvGr', 'TotalBath', 'GrLivArea']]
y = train[target]

# Split for validation (optional)
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)

# Train model
model = LinearRegression()
model.fit(X_train_scaled, y_train)

# Save model and scaler
joblib.dump(model, 'simple_model.pkl')
joblib.dump(scaler, 'scaler.pkl')

print("Model trained and saved with square footage feature.")
