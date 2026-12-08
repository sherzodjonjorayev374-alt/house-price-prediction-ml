<h1 align="center">🏠 House Price Prediction</h1>
<p align="center">
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white"/>
  <img src="https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white"/>
  <img src="https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white"/>
  <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge"/>
</p>

<p align="center">A complete, production-style ML workflow: data → features → model selection → evaluation → REST API.</p>

## 🧪 Workflow
1. Load **California Housing** (20,640 districts, downloaded by scikit-learn)
2. Feature engineering (`RoomsPerPerson`, `BedroomRatio`)
3. Compare **Ridge · Random Forest · Gradient Boosting** with 5-fold CV
4. Evaluate the best model on a held-out test set (R², MAE, RMSE → `metrics.json`)
5. Serve predictions with **FastAPI**

## 🚀 Usage
```bash
pip install -r requirements.txt
python train.py                 # trains, prints metrics, saves model.joblib
uvicorn api:app --reload        # http://127.0.0.1:8000/docs
```

```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"MedInc":8.3,"HouseAge":41,"AveRooms":6.9,"AveBedrms":1.0,"Population":322,"AveOccup":2.5,"Latitude":37.88,"Longitude":-122.23}'
```

## 📄 License
MIT © Sherzodjon Jorayev
