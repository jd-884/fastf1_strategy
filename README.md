# 🏎️ Pit Stop & Tire Strategy Simulator

A data-driven **Formula 1 race strategy simulator** built with **FastF1, scikit-learn, and Plotly**.  
The project loads historical race data, trains a machine learning model to predict lap times, and simulates alternative pit stop strategies.  

---

## 🚀 Features
- 📡 **Historical Race Data** from FastF1 (timing, laps, tires).  
- 🧠 **Machine Learning Model** (RandomForestRegressor) for lap time prediction.  
- 🔄 **Strategy Simulation**: test one-stop, two-stop, or custom pit stop timings.  
- 📊 **Interactive Plotly Dashboard** to compare actual vs simulated strategies.  

---

## 🛠️ Installation

Clone the repo and create a virtual environment:

```bash
git clone https://github.com/yourusername/fast_f1_race_strategy.git
cd fast_f1_race_strategy

python -m venv .venv
source .venv/bin/activate   # Mac/Linux
.venv\Scripts\activate      # Windows
