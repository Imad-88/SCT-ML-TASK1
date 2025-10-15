from flask import Flask, request, render_template_string
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import io
import base64

app = Flask(__name__)

# Load model and scaler
model = joblib.load('simple_model.pkl')
scaler = joblib.load('scaler.pkl')

# Load training data for graph
train_data = pd.read_csv('train.csv')
train_data = train_data.fillna(train_data.median(numeric_only=True))
train_data['TotalBath'] = train_data['FullBath'] + 0.5 * train_data['HalfBath']
X_train = train_data[['BedroomAbvGr', 'TotalBath', 'GrLivArea']]
y_train = train_data['SalePrice']
X_train_scaled = scaler.transform(X_train)
y_pred_train = model.predict(X_train_scaled)

# Load test data and combine with train data for slider ranges
test_data = pd.read_csv('test.csv')
combined_data = pd.concat([train_data, test_data], ignore_index=True)
combined_data = combined_data.fillna(combined_data.median(numeric_only=True))
combined_data['TotalBath'] = combined_data['FullBath'] + 0.5 * combined_data['HalfBath']

# Calculate slider ranges and defaults from combined dataset
bedrooms_min = int(combined_data['BedroomAbvGr'].min())
bedrooms_max = int(combined_data['BedroomAbvGr'].max())
default_bedrooms = int(combined_data['BedroomAbvGr'].median())

bathrooms_min = float(combined_data['TotalBath'].min())
bathrooms_max = float(combined_data['TotalBath'].max())
default_bathrooms = float(combined_data['TotalBath'].median())

sqft_min = 407
sqft_max = 5095
default_sqft = int(combined_data['GrLivArea'].median())

# Global variable to store the latest prediction
latest_prediction = None

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <title>Smart Home Valuation</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet" />
    <link href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0/css/all.min.css" rel="stylesheet" />
    <style>
        body {
            background: linear-gradient(135deg, #e3f2fd 0%, #f3e5f5 100%);
            min-height: 100vh;
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            position: relative;
        }
        body::before {
            content: '';
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            bottom: 0;
            background-image: url('data:image/svg+xml;base64,PHN2ZyB3aWR0aD0iNjAiIGhlaWdodD0iNjAiIHhtbG5zPSJodHRwOi8vd3d3LnczLm9yZy8yMDAwL3N2ZyI+PGRlZnM+PHBhdHRlcm4gaWQ9ImdyaWQiIHdpZHRoPSI2MCIgaGVpZ2h0PSI2MCIgcGF0dGVyblVuaXRzPSJ1c2VyU3BhY2VPblVzZSI+PHBhdGggZD0iTSAxMCAwIEwgMCAwIDAgMTAiIGZpbGw9Im5vbmUiIHN0cm9rZT0iIzAwMDAwMCIgc3Ryb2tlLW9wYWNpdHk9IjAuMDUiIHN0cm9rZS13aWR0aD0iMSIvPjwvcGF0dGVybj48L2RlZnM+PHJlY3Qgd2lkdGg9IjEwMCUiIGhlaWdodD0iMTAwJSIgZmlsbD0idXJsKCNncmlkKSIvPjwvc3ZnPg==');
            opacity: 0.5;
            pointer-events: none;
        }
        .hero-section {
            padding: 4rem 0;
            text-align: center;
            position: relative;
            z-index: 1;
        }
        .hero-title {
            font-size: 3rem;
            font-weight: 700;
            background: linear-gradient(90deg, #1976d2, #7b1fa2, #1976d2);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
            margin-bottom: 1rem;
        }
        .hero-subtitle {
            font-size: 1.25rem;
            color: #666;
            max-width: 600px;
            margin: 0 auto 3rem;
        }
        .feature-cards {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 1.5rem;
            max-width: 800px;
            margin: 0 auto 3rem;
        }
        .feature-card {
            background: rgba(255, 255, 255, 0.8);
            backdrop-filter: blur(10px);
            border: 1px solid #e0e0e0;
            border-radius: 1rem;
            padding: 1.5rem;
            transition: all 0.3s ease;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        }
        .feature-card:hover {
            border-color: #1976d2;
            box-shadow: 0 8px 12px rgba(0, 0, 0, 0.15);
        }
        .feature-icon {
            width: 3rem;
            height: 3rem;
            border-radius: 0.75rem;
            background: #e3f2fd;
            display: flex;
            align-items: center;
            justify-content: center;
            margin-bottom: 1rem;
            color: #1976d2;
            font-size: 1.5rem;
        }
        .calculator {
            max-width: 400px;
            margin: 0 auto;
            background: rgba(255, 255, 255, 0.9);
            backdrop-filter: blur(10px);
            border: 1px solid #e0e0e0;
            border-radius: 1rem;
            padding: 2rem;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        }
        .calculator h2 {
            text-align: center;
            margin-bottom: 1.5rem;
            font-weight: 600;
        }
        .form-label {
            font-weight: 600;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        .custom-slider {
            -webkit-appearance: none;
            appearance: none;
            width: 100%;
            height: 8px;
            border-radius: 5px;
            background: linear-gradient(to right, #1976d2 0%, #7b1fa2 100%);
            outline: none;
            transition: background 0.3s ease;
        }
        .custom-slider::-webkit-slider-thumb {
            -webkit-appearance: none;
            appearance: none;
            width: 20px;
            height: 20px;
            border-radius: 50%;
            background: #1976d2;
            cursor: pointer;
            box-shadow: 0 2px 6px rgba(0, 0, 0, 0.2);
            transition: transform 0.2s ease, box-shadow 0.2s ease;
        }
        .custom-slider::-webkit-slider-thumb:hover {
            transform: scale(1.2);
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.3);
        }
        .custom-slider::-moz-range-thumb {
            width: 20px;
            height: 20px;
            border-radius: 50%;
            background: #1976d2;
            cursor: pointer;
            border: none;
            box-shadow: 0 2px 6px rgba(0, 0, 0, 0.2);
            transition: transform 0.2s ease, box-shadow 0.2s ease;
        }
        .custom-slider::-moz-range-thumb:hover {
            transform: scale(1.2);
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.3);
        }
        .animate-fade-in {
            animation: fadeIn 0.5s ease-in both;
        }
        @keyframes fadeIn {
            0% { opacity: 0; }
            100% { opacity: 1; }
        }
        .typewriter {
            overflow: hidden;
            border-right: 0.15em solid #1976d2;
            white-space: nowrap;
            animation: typing 3.5s steps(40, end), blink-caret 0.75s step-end infinite;
        }
        @keyframes typing {
            from { width: 0; }
            to { width: 100%; }
        }
        @keyframes blink-caret {
            from, to { border-color: transparent; }
            50% { border-color: #1976d2; }
        }
        .animate-button {
            transition: transform 0.3s ease, box-shadow 0.3s ease;
        }
        .animate-button:hover {
            transform: scale(1.05) translateY(-2px);
            box-shadow: 0 6px 20px rgba(25, 118, 210, 0.4);
        }
        .btn-primary {
            background: #1976d2;
            border: none;
            width: 100%;
            padding: 0.75rem;
            border-radius: 0.5rem;
            transition: background 0.3s ease;
        }
        .btn-primary:hover {
            background: #1565c0;
        }
        .alert-success {
            background: #e8f5e8;
            color: #2e7d32;
            border: 1px solid #c8e6c9;
            border-radius: 0.5rem;
            padding: 1rem;
            margin-top: 1rem;
            text-align: center;
            font-weight: 600;
        }
        .alert-danger {
            background: #ffebee;
            color: #c62828;
            border: 1px solid #ffcdd2;
            border-radius: 0.5rem;
            padding: 1rem;
            margin-top: 1rem;
            text-align: center;
            font-weight: 600;
        }
        .footer {
            text-align: center;
            margin-top: 4rem;
            padding: 2rem 0;
            color: #666;
            font-size: 0.875rem;
        }
        .graph-link {
            display: block;
            margin-top: 1rem;
            text-align: center;
            color: #1976d2;
            font-weight: 600;
            text-decoration: none;
        }
        .graph-link:hover {
            text-decoration: underline;
        }
        @media (max-width: 768px) {
            .hero-title {
                font-size: 2rem;
            }
            .hero-subtitle {
                font-size: 1rem;
            }
        }
    </style>
</head>
<body>
    <div class="hero-section">
        <h1 class="hero-title">Smart Home Valuation</h1>
        <p class="hero-subtitle typewriter">Get instant, accurate property price estimates powered by advanced analytics</p>



        <div class="calculator">
            <h2><i class="fas fa-calculator me-2"></i>Price Calculator</h2>
            <form method="POST" novalidate onsubmit="validateForm(event)">
                <div class="mb-4">
                    <label for="bedrooms" class="form-label">Number of Bedrooms</label>
                    <input type="number" class="form-control" id="bedrooms" name="bedrooms" min="0" max="6" step="1" value="{{ request.form.get('bedrooms', '') }}" required oninput="validateBedrooms(this)" />
                </div>
                <div class="mb-4">
                    <label for="bathrooms" class="form-label">Number of Bathrooms</label>
                    <input type="number" class="form-control" id="bathrooms" name="bathrooms" min="0" max="5" step="0.5" value="{{ request.form.get('bathrooms', '') }}" required oninput="validateBathrooms(this)" />
                </div>
                <div class="mb-4">
                    <label for="sqft" class="form-label">Square Footage (407 - 5095)</label>
                    <input type="number" class="form-control" id="sqft" name="sqft" min="{{ sqft_min }}" max="{{ sqft_max }}" step="1" value="{{ request.form.get('sqft', '') }}" required oninput="validateSqft(this)" />
                </div>
                <button type="submit" class="btn btn-primary animate-button">
                    <i class="fas fa-search me-2"></i>Predict Price
                </button>
            </form>
            {% if prediction %}
            <div class="alert alert-success animate-fade-in">Predicted Sale Price: ${{ "%.2f"|format(prediction) }}</div>
            {% endif %}
            {% if error %}
            <div class="alert alert-danger animate-fade-in">{{ error }}</div>
            {% endif %}
    <a href="/graph" class="graph-link">View Actual vs Predicted Price Graph</a>
    <a href="/actual" class="graph-link">View Actual Sale Prices from Dataset</a>
</div>

<!-- Removed fontawesome kit script due to CORS issues -->

        <div class="footer">
            <p>© 2025 Smart Home Valuation. Estimates are for informational purposes only.</p>
        </div>
    </div>

    <script>
        function validateBedrooms(input) {
            const value = parseFloat(input.value);
            const min = 0;
            const max = 6;
            const errorDivId = 'bedroomsError';
            let errorDiv = document.getElementById(errorDivId);
            if (!errorDiv) {
                errorDiv = document.createElement('div');
                errorDiv.id = errorDivId;
                errorDiv.style.color = '#c62828';
                errorDiv.style.marginTop = '0.5rem';
                errorDiv.style.fontWeight = '600';
                input.parentNode.appendChild(errorDiv);
            }
            if (isNaN(value) || value < min || value > max || value % 1 !== 0) {
                errorDiv.textContent = 'Number of bedrooms must be an integer between 0 and 6.';
                input.classList.add('is-invalid');
                input.setAttribute('data-invalid', 'true');
            } else {
                errorDiv.textContent = '';
                input.classList.remove('is-invalid');
                input.removeAttribute('data-invalid');
            }
        }

        function validateBathrooms(input) {
            const value = parseFloat(input.value);
            const min = 0;
            const max = 5;
            const errorDivId = 'bathroomsError';
            let errorDiv = document.getElementById(errorDivId);
            if (!errorDiv) {
                errorDiv = document.createElement('div');
                errorDiv.id = errorDivId;
                errorDiv.style.color = '#c62828';
                errorDiv.style.marginTop = '0.5rem';
                errorDiv.style.fontWeight = '600';
                input.parentNode.appendChild(errorDiv);
            }
            if (isNaN(value) || value < min || value > max || (value * 2) % 1 !== 0) {
                errorDiv.textContent = 'Number of bathrooms must be between 0 and 5 in 0.5 increments.';
                input.classList.add('is-invalid');
                input.setAttribute('data-invalid', 'true');
            } else {
                errorDiv.textContent = '';
                input.classList.remove('is-invalid');
                input.removeAttribute('data-invalid');
            }
        }

        function validateSqft(input) {
            const value = parseFloat(input.value);
            const min = 407;
            const max = 5095;
            const errorDivId = 'sqftError';
            let errorDiv = document.getElementById(errorDivId);
            if (!errorDiv) {
                errorDiv = document.createElement('div');
                errorDiv.id = errorDivId;
                errorDiv.style.color = '#c62828';
                errorDiv.style.marginTop = '0.5rem';
                errorDiv.style.fontWeight = '600';
                input.parentNode.appendChild(errorDiv);
            }
            if (isNaN(value) || value < min || value > max || value % 1 !== 0) {
                errorDiv.textContent = 'Square footage must be an integer between 407 and 5095.';
                input.classList.add('is-invalid');
                input.setAttribute('data-invalid', 'true');
            } else {
                errorDiv.textContent = '';
                input.classList.remove('is-invalid');
                input.removeAttribute('data-invalid');
            }
        }

        function validateForm(event) {
            const bedroomsInput = document.getElementById('bedrooms');
            const bathroomsInput = document.getElementById('bathrooms');
            const sqftInput = document.getElementById('sqft');
            if (bedroomsInput.hasAttribute('data-invalid')) {
                event.preventDefault();
                alert('Please correct the invalid number of bedrooms before submitting.');
                bedroomsInput.focus();
                return;
            }
            if (bathroomsInput.hasAttribute('data-invalid')) {
                event.preventDefault();
                alert('Please correct the invalid number of bathrooms before submitting.');
                bathroomsInput.focus();
                return;
            }
            if (sqftInput.hasAttribute('data-invalid')) {
                event.preventDefault();
                alert('Please correct the invalid square footage before submitting.');
                sqftInput.focus();
                return;
            }
        }
    </script>
</body>
</html>
"""

GRAPH_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <title>Actual vs Predicted Prices</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet" />
    <style>
        body {
            background: #f8f9fa;
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            padding: 20px;
        }
        h1 {
            text-align: center;
            margin-bottom: 20px;
            color: #333;
        }
        .container {
            max-width: 900px;
            margin: auto;
            background: white;
            padding: 20px;
            border-radius: 15px;
            box-shadow: 0 8px 24px rgba(0,0,0,0.1);
        }
        img {
            display: block;
            margin: auto;
            max-width: 100%;
            height: auto;
            border-radius: 10px;
        }
        a.back-link {
            display: block;
            margin-top: 15px;
            text-align: center;
            color: #667eea;
            font-weight: 600;
            text-decoration: none;
        }
        a.back-link:hover {
            text-decoration: underline;
        }
    </style>
</head>
<body>
    <h1>Actual vs Predicted House Prices</h1>
    <div class="container">
        <img src="data:image/png;base64,{{ plot_url }}" alt="Actual vs Predicted Prices Graph" />
        <a href="/" class="back-link">Back to Prediction</a>
    </div>
</body>
</html>
"""

ACTUAL_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <title>Actual Sale Prices from Dataset</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet" />
    <style>
        body {
            background: #f8f9fa;
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            padding: 20px;
        }
        h1 {
            text-align: center;
            margin-bottom: 20px;
            color: #333;
        }
        .container {
            max-width: 900px;
            margin: auto;
            background: white;
            padding: 20px;
            border-radius: 15px;
            box-shadow: 0 8px 24px rgba(0,0,0,0.1);
        }
        table {
            width: 100%;
            margin-top: 20px;
        }
        th, td {
            text-align: center;
            padding: 10px;
        }
        a.back-link {
            display: block;
            margin-top: 15px;
            text-align: center;
            color: #667eea;
            font-weight: 600;
            text-decoration: none;
        }
        a.back-link:hover {
            text-decoration: underline;
        }
    </style>
</head>
<body>
    <h1>Actual Sale Prices from Dataset</h1>
    <div class="container">
        <p class="text-center">Here are some sample actual sale prices from the training dataset:</p>
        <table class="table table-striped">
            <thead>
                <tr>
                    <th>Bedrooms</th>
                    <th>Bathrooms</th>
                    <th>Square Footage</th>
                    <th>Actual Sale Price</th>
                </tr>
            </thead>
            <tbody>
                {% for house in houses %}
                <tr>
                    <td>{{ house.BedroomAbvGr }}</td>
                    <td>{{ house.TotalBath }}</td>
                    <td>{{ house.GrLivArea }}</td>
                    <td>${{ "%.2f"|format(house.SalePrice) }}</td>
                </tr>
                {% endfor %}
            </tbody>
        </table>
        <a href="/" class="back-link">Back to Prediction</a>
    </div>
</body>
</html>
"""

@app.route('/', methods=['GET', 'POST'])
def home():
    global latest_prediction
    prediction = None
    error = None
    if request.method == 'POST':
        bedrooms_str = request.form.get('bedrooms', '').strip()
        bathrooms_str = request.form.get('bathrooms', '').strip()
        sqft_str = request.form.get('sqft', '').strip()

        if not bedrooms_str or not bathrooms_str or not sqft_str:
            error = "Please enter number of bedrooms, bathrooms, and square footage."
            return render_template_string(HTML_TEMPLATE, prediction=None, error=error)

        try:
            bedrooms = float(bedrooms_str)
            bathrooms = float(bathrooms_str)
            sqft = float(sqft_str)
        except ValueError:
            error = "Invalid input: Please enter valid numbers for bedrooms, bathrooms, and square footage."
            return render_template_string(HTML_TEMPLATE, prediction=None, error=error)

        try:
            print(f"Input values: bedrooms={bedrooms}, bathrooms={bathrooms}, sqft={sqft}")
            features_df = pd.DataFrame([[bedrooms, bathrooms, sqft]], columns=['BedroomAbvGr', 'TotalBath', 'GrLivArea'])
            print(f"Features DataFrame: {features_df}")
            features_scaled = scaler.transform(features_df)
            print(f"Scaled features: {features_scaled}")
            prediction = model.predict(features_scaled)[0]
            print(f"Prediction: {prediction}")
            latest_prediction = prediction
        except Exception as e:
            error = f"Prediction failed: {str(e)}"
            return render_template_string(HTML_TEMPLATE, prediction=None, error=error)

    return render_template_string(HTML_TEMPLATE, prediction=prediction, error=error, default_bedrooms=default_bedrooms, default_bathrooms=default_bathrooms, default_sqft=default_sqft, bedrooms_min=bedrooms_min, bedrooms_max=bedrooms_max, bathrooms_min=bathrooms_min, bathrooms_max=bathrooms_max, sqft_min=sqft_min, sqft_max=sqft_max)

@app.route('/predict', methods=['POST'])
def predict():
    bedrooms_str = request.form.get('bedrooms', '').strip()
    bathrooms_str = request.form.get('bathrooms', '').strip()
    sqft_str = request.form.get('sqft', '').strip()

    if not bedrooms_str or not bathrooms_str or not sqft_str:
        return {'error': "Please enter number of bedrooms, bathrooms, and square footage."}

    try:
        bedrooms = float(bedrooms_str)
        bathrooms = float(bathrooms_str)
        sqft = float(sqft_str)
    except ValueError:
        return {'error': "Invalid input: Please enter valid numbers for bedrooms, bathrooms, and square footage."}

    features_df = pd.DataFrame([[bedrooms, bathrooms, sqft]], columns=['BedroomAbvGr', 'TotalBath', 'GrLivArea'])
    features_scaled = scaler.transform(features_df)
    prediction = model.predict(features_scaled)[0]
    return {'prediction': float(prediction)}

@app.route('/welcome', methods=['GET'])
def welcome():
    print(f"Request received: {request.method} {request.path}")
    return {"message": "Welcome to the Flask API Service!"}

@app.route('/graph')
def graph():
    # Plot actual vs predicted prices
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(y_train, y_pred_train, alpha=0.5, color='#667eea', label='Training Data')
    ax.plot([y_train.min(), y_train.max()], [y_train.min(), y_train.max()], 'r--', lw=2, label='Perfect Prediction')
    if latest_prediction is not None:
        ax.scatter([latest_prediction], [latest_prediction], color='red', s=100, marker='x', label=f'Latest Prediction: ${latest_prediction:.2f}')
    ax.set_xlabel('Actual Sale Price')
    ax.set_ylabel('Predicted Sale Price')
    ax.set_title('Actual vs Predicted House Prices')
    ax.grid(True)
    ax.legend()

    # Save plot to PNG image in memory
    img = io.BytesIO()
    plt.savefig(img, format='png', bbox_inches='tight')
    plt.close(fig)
    img.seek(0)
    plot_url = base64.b64encode(img.getvalue()).decode()

    return render_template_string(GRAPH_TEMPLATE, plot_url=plot_url)

@app.route('/actual')
def actual():
    # Select 10 random houses from the dataset
    sample_houses = train_data[['BedroomAbvGr', 'TotalBath', 'GrLivArea', 'SalePrice']].sample(n=10, random_state=42)
    houses = sample_houses.to_dict('records')
    return render_template_string(ACTUAL_TEMPLATE, houses=houses)

if __name__ == '__main__':
    app.run(debug=True)
