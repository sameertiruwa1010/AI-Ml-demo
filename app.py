from flask import Flask, render_template, request
from sklearn.tree import DecisionTreeClassifier

app = Flask(__name__)

# Dataset
X = [[5], [16], [25], [70]]
y = ["Child", "Teen", "Adult", "Senior"]

# Train model
model = DecisionTreeClassifier()
model.fit(X, y)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    age = int(request.form['age'])
    result = model.predict([[age]])
    return f"Predicted Category: {result[0]}"

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
