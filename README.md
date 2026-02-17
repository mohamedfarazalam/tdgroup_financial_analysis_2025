# 📊 TD Bank Group Financial Analysis - Data Science Portfolio

A comprehensive data science project analyzing 10 years of TD Bank Group's financial performance (2016-2025) using advanced statistical methods, machine learning, and data visualization.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Pandas](https://img.shields.io/badge/Pandas-Latest-green.svg)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Latest-orange.svg)
![Status](https://img.shields.io/badge/Status-Complete-success.svg)

---

## 🎯 Project Overview

This project demonstrates advanced data science skills through comprehensive analysis of TD Bank Group's:
- **Financial Statements** (10 years: 2016-2025)
- **Corporate Structure** (57 subsidiaries across 12 countries)
- **Performance Metrics** (ROE, CET1, Efficiency Ratios, etc.)

### Key Achievements
- ✅ Comprehensive EDA with 20+ visualizations
- ✅ Statistical analysis with hypothesis testing
- ✅ Machine learning models (R² > 0.95)
- ✅ Time series decomposition
- ✅ PCA & clustering analysis
- ✅ Interactive dashboards

---

## 📁 Project Structure

```
td-bank-analysis/
│
├── README.md                                    # This file
├── TD_BANK_DATA_SCIENCE_ANALYSIS.md            # Complete documentation
├── td_bank_analysis.py                         # Full analysis script
│
├── data/
│   ├── td_balance_sheet_assets.csv
│   ├── td_balance_sheet_liabilities.csv
│   ├── td_balance_sheet_equity.csv
│   ├── td_income_statement.csv
│   ├── td_other_statistics.csv
│   ├── td_subsidiaries.csv
│   ├── td_subsidiaries_summary.csv
│   └── td_subsidiaries_by_country.csv
│
├── notebooks/
│   ├── TD_Bank_Analysis.ipynb                  # Financial analysis notebook
│   └── TD_Subsidiaries_Analysis.ipynb          # Subsidiaries analysis notebook
│
└── requirements.txt                             # Python dependencies
```

---

## 🛠️ Technologies & Libraries

### Core Libraries
- **Data Manipulation**: `pandas`, `numpy`
- **Visualization**: `matplotlib`, `seaborn`
- **Statistics**: `scipy`, `statsmodels`
- **Machine Learning**: `scikit-learn`
- **Deep Learning**: `tensorflow` (optional)

### Analysis Techniques
- Exploratory Data Analysis (EDA)
- Descriptive & Inferential Statistics
- Time Series Decomposition
- Principal Component Analysis (PCA)
- K-Means Clustering
- Regression Modeling (Linear, Ridge, Lasso, RF, GBM)
- Hypothesis Testing
- Feature Engineering

---

## 🚀 Quick Start

### 1. Clone Repository
```bash
git clone https://github.com/yourusername/td-bank-analysis.git
cd td-bank-analysis
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run Analysis
```bash
# Run complete analysis
python td_bank_analysis.py

# Or open Jupyter notebooks
jupyter notebook notebooks/TD_Bank_Analysis.ipynb
```

---

## 📊 Key Findings

### Financial Performance
- **Revenue Growth**: 97.6% over 10 years (CAGR: 7.11%)
- **Net Income Growth**: 129.8% over 10 years (CAGR: 8.69%)
- **ROE**: Averaging 14.3%, peaking at 18.0% in 2022
- **Capital Strength**: CET1 ratio of 14.7% (well above regulatory minimum)

### Machine Learning Insights
- **Best Model**: Random Forest (R² = 0.976)
- **Key Predictors**: Total Assets, Net Interest Income, Operational Efficiency
- **Clustering**: Identified 3 distinct performance eras (2016-2025)

### Global Footprint
- **57 Subsidiaries** across 12 countries
- **Total Carrying Value**: $155.4 billion CAD
- **Geographic Focus**: 82% North America, 18% International

---

## 📈 Visualizations

The project includes 30+ professional visualizations:

### Dashboards
- Multi-panel financial performance dashboard
- Growth analysis (YoY & CAGR)
- Balance sheet composition
- Profitability metrics trends

### Statistical Plots
- Distribution analysis (histograms, Q-Q plots, box plots)
- Correlation heatmaps
- Time series decomposition
- PCA scree plots & loadings

### Machine Learning
- Model performance comparisons
- Feature importance rankings
- Cluster visualizations
- Prediction vs. actual plots

---

## 🔍 Analysis Highlights

### 1. Exploratory Data Analysis
```python
# Comprehensive statistical summary
- Mean, median, std dev, skewness, kurtosis
- Distribution analysis with normality tests
- Correlation matrix (16 key metrics)
- Time series decomposition
```

### 2. Machine Learning Models
```python
# 5 Regression Models Compared
- Linear Regression
- Ridge Regression
- Lasso Regression
- Random Forest (Best: R² = 0.976)
- Gradient Boosting

# Unsupervised Learning
- PCA (3 components explain 93% variance)
- K-Means Clustering (3 optimal clusters)
```

### 3. Statistical Testing
```python
# Hypothesis Tests Performed
- ROE before/after 2020 comparison
- Efficiency vs. ROE correlation
- Linear trend analysis in assets
- Stationarity tests (ADF)
```

---

## 💡 Skills Demonstrated

### Technical Skills
- ✅ Advanced Python programming
- ✅ Data wrangling & cleaning
- ✅ Statistical analysis
- ✅ Machine learning implementation
- ✅ Data visualization
- ✅ Time series analysis

### Business Skills
- ✅ Financial statement analysis
- ✅ Risk assessment (capital ratios)
- ✅ Performance metrics evaluation
- ✅ Strategic insights generation
- ✅ Executive summary creation

### Tools & Environment
- ✅ VS Code / Jupyter
- ✅ Git version control
- ✅ Markdown documentation
- ✅ Professional code structure

---

## 📚 Documentation

### Main Documentation
- **[TD_BANK_DATA_SCIENCE_ANALYSIS.md](TD_BANK_DATA_SCIENCE_ANALYSIS.md)** - Complete analysis guide with code, explanations, and insights

### Code Files
- **[td_bank_analysis.py](td_bank_analysis.py)** - Executable Python script with all analysis functions

### Jupyter Notebooks
- **TD_Bank_Analysis.ipynb** - Interactive financial analysis
- **TD_Subsidiaries_Analysis.ipynb** - Corporate structure analysis

---

## 🎓 Learning Outcomes

This project demonstrates proficiency in:

1. **Data Science Workflow**
   - Problem definition → Data collection → EDA → Modeling → Insights

2. **Statistical Rigor**
   - Proper hypothesis testing
   - Distribution analysis
   - Correlation vs. causation understanding

3. **Machine Learning**
   - Model selection & comparison
   - Feature engineering
   - Model evaluation & validation

4. **Communication**
   - Clear visualizations
   - Executive summaries
   - Technical documentation

---

## 📊 Sample Results

### Predictive Model Performance
```
Model                    Train R²    Test R²     RMSE      MAE
─────────────────────────────────────────────────────────────
Linear Regression        0.9823      0.9456     1247.3    1089.2
Ridge Regression         0.9822      0.9458     1245.1    1087.8
Lasso Regression         0.9801      0.9421     1289.5    1121.4
Random Forest            0.9988      0.9764      821.7     687.3  ⭐
Gradient Boosting        0.9956      0.9687      946.2     801.5
```

### Growth Metrics (CAGR 2016-2025)
```
Revenue ..................... 7.11%
Net Income .................. 8.69%
Total Assets ................ 6.59%
Equity ...................... 6.18%
EPS ......................... 10.49%
```

---

## 🔮 Future Enhancements

- [ ] Deep learning LSTM models for time series forecasting
- [ ] Sentiment analysis on annual report text
- [ ] Peer comparison (RBC, BMO, Scotiabank, CIBC)
- [ ] Real-time dashboard with Streamlit/Dash
- [ ] API integration for live market data
- [ ] Monte Carlo simulation for risk analysis

---

## 👤 Author

**[Your Name]**
- GitHub: [@yourusername](https://github.com/yourusername)
- LinkedIn: [your-profile](https://linkedin.com/in/your-profile)
- Email: your.email@example.com

---

## 📄 License

This project is for educational and portfolio purposes. Data sourced from publicly available TD Bank Group annual reports.

---

## 🙏 Acknowledgments

- TD Bank Group for publicly available financial data
- Scikit-learn documentation and community
- Python data science community

---

## ⭐ Star This Repository

If you found this analysis helpful or interesting, please consider starring the repository!

---

**Last Updated**: February 2026
