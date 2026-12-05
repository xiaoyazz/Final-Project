# Bike Sharing Demand Prediction (Regression with PyCaret)

INFO40975 Artificial Intelligence: Final Project (Project 8)

## Abstract

This project predicts the hourly number of rented bikes (cnt) from the UCI Bike Sharing dataset (17,379 hourly records, 2011–2012), using calendar and weather attributes. I excluded the casual and registered columns because they add up to the target. Using PyCaret, I compared 18 regression algorithms with 10-fold cross-validation, tuned the best model (LightGBM), and built blending and stacking ensembles. Tree-based models clearly outperformed linear models (R² about 0.95 vs. 0.40). My final model, a stacking ensemble of LightGBM, Extra Trees and Random Forest, achieved an R² of 0.950 in cross-validation, 0.951 on the test set and 0.958 on unseen data, with a mean absolute error of about 24 bikes per hour. Hour of day, year and temperature were the most important predictors.

## Video Presentation

[Watch the video](VIDEO_LINK_HERE)

## Results

| Model | CV R² | CV MAE | CV RMSE |
|---|---|---|---|
| **Stacking (LightGBM + Extra Trees + Random Forest)** | **0.950** | **24.75** | **40.19** |
| Blending (voting) | 0.949 | 24.96 | 40.62 |
| LightGBM (tuned) | 0.949 | 26.62 | 40.63 |
| Extra Trees | 0.944 | 26.23 | 42.78 |
| Random Forest | 0.941 | 26.79 | 44.06 |
| Ridge Regression | 0.398 | 104.87 | 140.16 |

On the 5% of the data that was held out as unseen, the final model scored R² = 0.958, MAE = 23.96 and RMSE = 38.20.

## Files

- `Final_Project.ipynb`: the full notebook (data exploration, setup, model comparison, tuning, ensembles, SHAP interpretation, final predictions)
- `hour.csv`: the hourly bike sharing data

## How to Run

PyCaret 3.3 needs Python 3.9–3.11.

```bash
pip install pycaret==3.3.2 seaborn "shap~=0.44.0"
```

On macOS, LightGBM also needs OpenMP: `brew install libomp`.

Open `Final_Project.ipynb` and run all cells. `hour.csv` must be in the same folder as the notebook.

## Dataset

Fanaee-T, H. (2013). Bike Sharing [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5W894

Fanaee-T, H., & Gama, J. (2014). Event labeling combining ensemble detectors and background knowledge. *Progress in Artificial Intelligence*, 2, 113–127.

## License

This project is licensed under the [MIT License](LICENSE).
