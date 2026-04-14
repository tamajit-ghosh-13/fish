import React, { useState } from "react";
import "./App.css";

const API_BASE_URL = process.env.REACT_APP_API_URL || "http://localhost:8000";

function App() {
  const [image, setImage] = useState(null);
  const [preview, setPreview] = useState(null);
  const [prediction, setPrediction] = useState(null);
  const [loading, setLoading] = useState(false);
  const [heatmapImage, setHeatmapImage] = useState(null);

  const handleImageChange = (e) => {
    const file = e.target.files[0];
    if (!file) return;
    setImage(file);
    const reader = new FileReader();
    reader.onload = (event) => setPreview(event.target.result);
    reader.readAsDataURL(file);
  };

  const handlePredict = async (useHeatmap = false) => {
    if (!image) {
      alert("Please select an image");
      return;
    }
    setLoading(true);
    setHeatmapImage(null);
    const formData = new FormData();
    formData.append("file", image);

    try {
      const endpoint = useHeatmap ? `${API_BASE_URL}/predict-with-heatmap` : `${API_BASE_URL}/predict`;
      const response = await fetch(endpoint, { method: "POST", body: formData });
      if (!response.ok) throw new Error("Prediction failed");
      const data = await response.json();
      setPrediction(data);
      if (useHeatmap && data.heatmap_image) {
        setHeatmapImage(`data:image/png;base64,${data.heatmap_image}`);
      }
    } catch (error) {
      alert(`Error: ${error.message}`);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="App">
      <div className="container">
        <h1>Fish Freshness Classifier</h1>
        <p className="subtitle">Upload a fish image for freshness prediction.</p>

        <input type="file" accept="image/*" onChange={handleImageChange} className="file-input" />

        {preview && (
          <div className="preview-section">
            <h3>Selected Image</h3>
            <img src={preview} alt="preview" className="preview-image" />
          </div>
        )}

        <div className="button-group">
          <button onClick={() => handlePredict(false)} disabled={!image || loading} className="btn btn-primary">
            {loading ? "Predicting..." : "Get Prediction"}
          </button>
          <button onClick={() => handlePredict(true)} disabled={!image || loading} className="btn btn-secondary">
            {loading ? "Analyzing..." : "Analyze with Heatmap"}
          </button>
        </div>

        {prediction && (
          <div className="results-section">
            <h2>Results</h2>
            <p>Class: {prediction.freshness}</p>
            <p>Confidence: {(prediction.confidence * 100).toFixed(2)}%</p>
          </div>
        )}

        {heatmapImage && (
          <div className="heatmap-section">
            <h3>Grad-CAM</h3>
            <img src={heatmapImage} alt="heatmap" className="heatmap-image" />
          </div>
        )}
      </div>
    </div>
  );
}

export default App;
