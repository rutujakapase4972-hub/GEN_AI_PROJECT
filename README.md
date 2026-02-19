# Pumpkin Seed Prediction System

A modern, dynamic Machine Learning web application built with Flask and Python. This system predicts pumpkin seed species based on morphological features.

## Features
- **Advanced UI**: responsive glassmorphism design.
- **Dynamic Predictions**: Real-time results using AJAX/Fetch API.
- **Interactive Data Visualization**: Feature analysis using Chart.js.
- **Machine Learning**: Random Forest/SVM model (serialized as .pkl).

## Tech Stack
- **Backend**: Flask, NumPy, Pickle, Scikit-learn
- **Frontend**: HTML5, Vanilla CSS, JavaScript (ES6+), Chart.js, Animate.css

## Installation

1. Clone the repository:
   ```bash
   git clone <repo-url>
   cd Flask
   ```

2. Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Run the application:
   ```bash
   python app.py
   ```

## Feature Description
The model uses the following features for prediction:
- Area
- Perimeter
- Major/Minor Axis Length
- Convex Area
- Equiv Diameter
- Eccentricity
- Solidity
- Extent
- Roundness
- Aspect Ratio
- Compactness
