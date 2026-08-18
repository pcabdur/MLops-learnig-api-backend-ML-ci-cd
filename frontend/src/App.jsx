import { useState } from "react";
import "./index.css";

const API_URL = "http://127.0.0.1:8000";

function App() {
  const [features, setFeatures] = useState({
    sepalLength: "5.1",
    sepalWidth: "3.5",
    petalLength: "1.4",
    petalWidth: "0.2",
  });

  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  function handleChange(event) {
    const { name, value } = event.target;

    setFeatures((previous) => ({
      ...previous,
      [name]: value,
    }));
  }

  async function handlePredict(event) {
    event.preventDefault();

    setLoading(true);
    setError("");
    setResult(null);

    try {
      const response = await fetch(`${API_URL}/predict`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          features: [
            Number(features.sepalLength),
            Number(features.sepalWidth),
            Number(features.petalLength),
            Number(features.petalWidth),
          ],
        }),
      });

      if (!response.ok) {
        throw new Error("Prediction request failed");
      }

      const data = await response.json();

      setResult(data);
    } catch  {
      setError(
        "Could not connect to the ML API. Make sure the FastAPI server is running."
      );
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="app">
      <div className="container">
        <header>
          <h1>Iris ML Predictor</h1>
          <p>
            Random Forest Machine Learning API
          </p>
        </header>

        <form onSubmit={handlePredict} className="prediction-form">
          <div className="form-group">
            <label>Sepal Length</label>
            <input
              type="number"
              step="0.1"
              name="sepalLength"
              value={features.sepalLength}
              onChange={handleChange}
              required
            />
          </div>

          <div className="form-group">
            <label>Sepal Width</label>
            <input
              type="number"
              step="0.1"
              name="sepalWidth"
              value={features.sepalWidth}
              onChange={handleChange}
              required
            />
          </div>

          <div className="form-group">
            <label>Petal Length</label>
            <input
              type="number"
              step="0.1"
              name="petalLength"
              value={features.petalLength}
              onChange={handleChange}
              required
            />
          </div>

          <div className="form-group">
            <label>Petal Width</label>
            <input
              type="number"
              step="0.1"
              name="petalWidth"
              value={features.petalWidth}
              onChange={handleChange}
              required
            />
          </div>

          <button type="submit" disabled={loading}>
            {loading ? "Predicting..." : "Predict"}
          </button>
        </form>

        {error && (
          <div className="error">
            {error}
          </div>
        )}

        {result && (
          <div className="result">
            <h2>Prediction Result</h2>

            <div className="prediction">
              {result.prediction.toUpperCase()}
            </div>

            <p>
              Confidence:{" "}
              <strong>
                {(result.confidence * 100).toFixed(2)}%
              </strong>
            </p>

            <p>
              Model Version:{" "}
              <strong>{result.model_version}</strong>
            </p>

            <h3>Class Probabilities</h3>

            <div className="probabilities">
              {Object.entries(result.class_probabilities).map(
                ([className, probability]) => (
                  <div
                    className="probability"
                    key={className}
                  >
                    <div className="probability-header">
                      <span>{className}</span>

                      <span>
                        {(probability * 100).toFixed(2)}%
                      </span>
                    </div>

                    <div className="bar">
                      <div
                        className="bar-fill"
                        style={{
                          width: `${probability * 100}%`,
                        }}
                      />
                    </div>
                  </div>
                )
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

export default App;