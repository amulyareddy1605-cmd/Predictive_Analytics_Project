# Predictive Analytics Project

## Project Overview
This repository contains a complete predictive analytics system for sales forecasting using historical sales data.

## Project Structure
- `dataset/` - generated historical sales dataset and cleaned dataset
- `notebooks/` - EDA and modeling notebook
- `src/` - reusable Python modules for data processing, modeling, and reporting
- `models/` - serialized trained model artifacts
- `streamlit_app/` - interactive Streamlit dashboard
- `reports/` - generated PDF business report
- `presentation/` - generated PowerPoint presentation
- `images/` - saved visualization assets
- `outputs/` - forecast exports and outputs

## Requirements
- Python 3.9+
- pandas
- numpy
- matplotlib
- plotly
- seaborn
- scikit-learn
- statsmodels
- streamlit
- joblib
- scipy
- python-pptx
- reportlab
- xgboost
- openpyxl

## Setup
1. Create a virtual environment.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Generate dataset and outputs:
   ```bash
   python -c "from src.data_processing import generate_sales_data; df=generate_sales_data(); df.to_csv('dataset/generated_sales_data.csv', index=False)"
   ```
4. Run the notebook:
   ```bash
   jupyter notebook notebooks/EDA_and_Modeling.ipynb
   ```
5. Start the dashboard from the project root:
   ```bash
   cd "c:\Users\akhil\OneDrive\Desktop\thiranex project\Predictive_Analytics_Project"
   python run_app.py
   ```

## Deliverables
- Generated dataset: `dataset/generated_sales_data.csv`
- Cleaned dataset: `dataset/cleaned_sales_data.csv`
- Jupyter notebook: `notebooks/EDA_and_Modeling.ipynb`
- Python source code: `src/`
- Serialized model: `models/best_sales_model.pkl`
- Streamlit dashboard: `streamlit_app/app.py`
- Forecast output: `outputs/sales_forecast.csv`
- Business report: `reports/project_report.pdf`
- Presentation: `presentation/project_presentation.pptx`

## Notes
- The dashboard includes EDA, forecasting, model comparison, and export options.
- The report and presentation are generated automatically from the project code.
