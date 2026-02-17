"""
TD Bank Group - Comprehensive Data Science Analysis
Advanced Financial Analytics & Corporate Structure Analysis (2016-2025)

This script contains all the analysis code from the markdown documentation.
Run this in VS Code with Python data science extensions.

Author: [Your Name]
Date: February 2026
"""

# ============================================================================
# PART 0: SETUP AND IMPORTS
# ============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Statistical libraries
from scipy import stats
from scipy.stats import normaltest, skew, kurtosis
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller

# Machine Learning libraries
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

# Visualization settings
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 10

# Display settings
pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', 100)
pd.set_option('display.float_format', '{:.2f}'.format)

print("✅ Environment setup complete!")


# ============================================================================
# PART 1: DATA LOADING
# ============================================================================

def load_all_data():
    """Load all financial and subsidiary datasets"""
    # Load financial datasets
    df_assets = pd.read_csv('td_balance_sheet_assets.csv')
    df_liabilities = pd.read_csv('td_balance_sheet_liabilities.csv')
    df_equity = pd.read_csv('td_balance_sheet_equity.csv')
    df_income = pd.read_csv('td_income_statement.csv')
    df_stats = pd.read_csv('td_other_statistics.csv')
    
    # Load subsidiaries datasets
    df_subsidiaries = pd.read_csv('td_subsidiaries.csv')
    df_sub_summary = pd.read_csv('td_subsidiaries_summary.csv')
    df_sub_country = pd.read_csv('td_subsidiaries_by_country.csv')
    
    print(f"📊 Loaded {len([df_assets, df_liabilities, df_equity, df_income, df_stats])} financial datasets")
    print(f"📊 Loaded {len([df_subsidiaries, df_sub_summary, df_sub_country])} subsidiary datasets")
    print(f"\n✅ Data loaded successfully!")
    
    return (df_assets, df_liabilities, df_equity, df_income, df_stats,
            df_subsidiaries, df_sub_summary, df_sub_country)


def inspect_dataframe(df, name):
    """Comprehensive dataframe inspection"""
    print(f"\n{'='*80}")
    print(f"Dataset: {name}")
    print(f"{'='*80}")
    print(f"Shape: {df.shape[0]} rows × {df.shape[1]} columns")
    print(f"\nColumn Data Types:")
    print(df.dtypes)
    print(f"\nMissing Values:")
    missing = df.isnull().sum()
    if missing.sum() > 0:
        print(missing[missing > 0])
    else:
        print("No missing values found!")
    print(f"\nBasic Statistics:")
    print(df.describe())
    return df.info()


# ============================================================================
# PART 2: EXPLORATORY DATA ANALYSIS
# ============================================================================

def comprehensive_stats(df, column):
    """Calculate detailed statistics for a column"""
    data = df[column].dropna()
    
    stats_dict = {
        'Mean': np.mean(data),
        'Median': np.median(data),
        'Std Dev': np.std(data),
        'Variance': np.var(data),
        'Min': np.min(data),
        'Max': np.max(data),
        'Range': np.max(data) - np.min(data),
        'Q1 (25%)': np.percentile(data, 25),
        'Q3 (75%)': np.percentile(data, 75),
        'IQR': np.percentile(data, 75) - np.percentile(data, 25),
        'Skewness': skew(data),
        'Kurtosis': kurtosis(data),
        'CV (%)': (np.std(data) / np.mean(data)) * 100 if np.mean(data) != 0 else 0
    }
    
    return pd.Series(stats_dict)


def statistical_summary(df_income, df_assets, df_equity, df_stats):
    """Generate comprehensive statistical summary"""
    key_metrics = ['Total_Revenue', 'Net_Income', 'Total_Assets', 'Total_Equity', 
                   'ROE_Pct', 'EPS_Basic', 'CET1_Ratio_Pct']
    
    stats_summary = pd.DataFrame()
    for metric in key_metrics:
        if metric in df_income.columns:
            stats_summary[metric] = comprehensive_stats(df_income, metric)
        elif metric in df_assets.columns:
            stats_summary[metric] = comprehensive_stats(df_assets, metric)
        elif metric in df_equity.columns:
            stats_summary[metric] = comprehensive_stats(df_equity, metric)
        elif metric in df_stats.columns:
            stats_summary[metric] = comprehensive_stats(df_stats, metric)
    
    print("\n" + "="*100)
    print("COMPREHENSIVE STATISTICAL ANALYSIS")
    print("="*100)
    print(stats_summary.round(2))
    return stats_summary


def analyze_distribution(data, name):
    """Comprehensive distribution analysis"""
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    
    # Histogram with KDE
    axes[0, 0].hist(data, bins=20, alpha=0.7, color='steelblue', edgecolor='black')
    axes[0, 0].axvline(data.mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {data.mean():.2f}')
    axes[0, 0].axvline(data.median(), color='green', linestyle='--', linewidth=2, label=f'Median: {data.median():.2f}')
    axes[0, 0].set_title(f'{name} - Distribution', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('Value')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Q-Q Plot
    stats.probplot(data, dist="norm", plot=axes[0, 1])
    axes[0, 1].set_title(f'{name} - Q-Q Plot (Normality Check)', fontsize=14, fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Box Plot
    axes[1, 0].boxplot(data, vert=True, patch_artist=True,
                       boxprops=dict(facecolor='lightblue', alpha=0.7),
                       medianprops=dict(color='red', linewidth=2))
    axes[1, 0].set_title(f'{name} - Box Plot (Outlier Detection)', fontsize=14, fontweight='bold')
    axes[1, 0].set_ylabel('Value')
    axes[1, 0].grid(True, alpha=0.3, axis='y')
    
    # Violin Plot
    parts = axes[1, 1].violinplot([data], vert=True, showmeans=True, showmedians=True)
    axes[1, 1].set_title(f'{name} - Violin Plot (Distribution Shape)', fontsize=14, fontweight='bold')
    axes[1, 1].set_ylabel('Value')
    axes[1, 1].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.show()
    
    # Normality test
    stat, p_value = normaltest(data)
    print(f"\n{'='*60}")
    print(f"Distribution Analysis: {name}")
    print(f"{'='*60}")
    print(f"Normality Test (D'Agostino-Pearson):")
    print(f"  Statistic: {stat:.4f}")
    print(f"  P-value: {p_value:.4f}")
    print(f"  Result: {'Normal Distribution ✓' if p_value > 0.05 else 'Non-Normal Distribution ✗'}")
    print(f"Skewness: {skew(data):.4f} {'(Right-skewed)' if skew(data) > 0 else '(Left-skewed)'}")
    print(f"Kurtosis: {kurtosis(data):.4f} {'(Heavy-tailed)' if kurtosis(data) > 0 else '(Light-tailed)'}")


def correlation_analysis(df_income, df_assets, df_liabilities, df_equity, df_stats):
    """Advanced correlation analysis with visualizations"""
    
    # Combine key metrics
    correlation_data = pd.DataFrame({
        'Year': df_income['Year'],
        'Total_Revenue': df_income['Total_Revenue'],
        'Net_Income': df_income['Net_Income'],
        'Total_Assets': df_assets['Total_Assets'],
        'Loans': df_assets['Loans_Net'],
        'Deposits': df_liabilities['Deposits'],
        'Total_Equity': df_equity['Total_Equity'],
        'ROE': df_stats['ROE_Pct'],
        'ROA': df_stats['ROA_CET1_Pct'],
        'CET1_Ratio': df_stats['CET1_Ratio_Pct'],
        'Efficiency_Ratio': df_stats['Efficiency_Ratio_Pct'],
        'NIM': df_stats['Net_Interest_Margin_Pct'],
        'EPS': df_stats['EPS_Basic'],
        'Stock_Price': df_stats['Closing_Price'],
        'PE_Ratio': df_stats['PE_Ratio'],
        'Book_Value': df_stats['Book_Value_Per_Share']
    })
    
    # Calculate correlation matrix
    corr_matrix = correlation_data.drop('Year', axis=1).corr()
    
    # Visualize with heatmap
    fig, ax = plt.subplots(figsize=(14, 12))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', 
                cmap='coolwarm', center=0, square=True, linewidths=1,
                cbar_kws={"shrink": 0.8}, ax=ax)
    plt.title('Financial Metrics Correlation Matrix', fontsize=16, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.show()
    
    # Find strongest correlations
    print("\n" + "="*80)
    print("STRONGEST POSITIVE CORRELATIONS (Top 10)")
    print("="*80)
    
    corr_pairs = []
    for i in range(len(corr_matrix.columns)):
        for j in range(i+1, len(corr_matrix.columns)):
            corr_pairs.append({
                'Metric 1': corr_matrix.columns[i],
                'Metric 2': corr_matrix.columns[j],
                'Correlation': corr_matrix.iloc[i, j]
            })
    
    corr_df = pd.DataFrame(corr_pairs)
    print(corr_df.nlargest(10, 'Correlation')[['Metric 1', 'Metric 2', 'Correlation']])
    
    print("\n" + "="*80)
    print("STRONGEST NEGATIVE CORRELATIONS (Top 10)")
    print("="*80)
    print(corr_df.nsmallest(10, 'Correlation')[['Metric 1', 'Metric 2', 'Correlation']])
    
    return corr_matrix


def time_series_analysis(data, metric_name, period=3):
    """Decompose time series into trend, seasonal, and residual components"""
    
    # Create time series
    ts_data = pd.Series(data.values, index=pd.date_range(start='2016', periods=len(data), freq='Y'))
    
    # Perform decomposition
    decomposition = seasonal_decompose(ts_data, model='additive', period=period)
    
    # Plot components
    fig, axes = plt.subplots(4, 1, figsize=(14, 12))
    
    # Original
    axes[0].plot(ts_data.index.year, ts_data.values, marker='o', linewidth=2, markersize=8, color='darkblue')
    axes[0].set_title(f'{metric_name} - Original Series', fontsize=14, fontweight='bold')
    axes[0].set_ylabel('Value')
    axes[0].grid(True, alpha=0.3)
    
    # Trend
    axes[1].plot(decomposition.trend.index.year, decomposition.trend.values, 
                 marker='s', linewidth=2, markersize=8, color='red')
    axes[1].set_title('Trend Component', fontsize=14, fontweight='bold')
    axes[1].set_ylabel('Trend')
    axes[1].grid(True, alpha=0.3)
    
    # Seasonal
    axes[2].plot(decomposition.seasonal.index.year, decomposition.seasonal.values,
                 marker='^', linewidth=2, markersize=8, color='green')
    axes[2].set_title('Seasonal Component', fontsize=14, fontweight='bold')
    axes[2].set_ylabel('Seasonal')
    axes[2].grid(True, alpha=0.3)
    
    # Residual
    axes[3].plot(decomposition.resid.index.year, decomposition.resid.values,
                 marker='D', linewidth=2, markersize=8, color='purple')
    axes[3].set_title('Residual Component', fontsize=14, fontweight='bold')
    axes[3].set_xlabel('Year')
    axes[3].set_ylabel('Residual')
    axes[3].grid(True, alpha=0.3)
    axes[3].axhline(y=0, color='black', linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    plt.show()
    
    # Stationarity test (Augmented Dickey-Fuller)
    adf_result = adfuller(ts_data.dropna())
    print(f"\n{'='*60}")
    print(f"Stationarity Test: {metric_name}")
    print(f"{'='*60}")
    print(f"ADF Statistic: {adf_result[0]:.4f}")
    print(f"P-value: {adf_result[1]:.4f}")
    print(f"Critical Values:")
    for key, value in adf_result[4].items():
        print(f"  {key}: {value:.4f}")
    print(f"\nResult: {'Stationary ✓' if adf_result[1] < 0.05 else 'Non-Stationary ✗'}")


# ============================================================================
# PART 3: ADVANCED VISUALIZATIONS
# ============================================================================

def create_financial_dashboard(df_income, df_assets, df_liabilities, df_equity, df_stats):
    """Multi-panel financial performance visualization"""
    
    fig = plt.figure(figsize=(20, 12))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
    
    # 1. Revenue Components
    ax1 = fig.add_subplot(gs[0, :2])
    width = 0.35
    x = np.arange(len(df_income['Year']))
    ax1.bar(x - width/2, df_income['Net_Interest_Income']/1000, width, 
            label='Net Interest Income', alpha=0.8, color='steelblue')
    ax1.bar(x + width/2, df_income['Non_Interest_Income']/1000, width,
            label='Non-Interest Income', alpha=0.8, color='orange')
    ax1.plot(x, df_income['Total_Revenue']/1000, 'ro-', linewidth=2, markersize=8,
             label='Total Revenue', markerfacecolor='red')
    ax1.set_xlabel('Year', fontweight='bold')
    ax1.set_ylabel('Amount (CAD Billions)', fontweight='bold')
    ax1.set_title('Revenue Components Analysis', fontsize=14, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(df_income['Year'])
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Profitability Metrics
    ax2 = fig.add_subplot(gs[0, 2])
    metrics = ['ROE_Pct', 'ROA_CET1_Pct', 'Net_Interest_Margin_Pct']
    latest_values = [df_stats.iloc[0][m] for m in metrics]
    colors = ['#2ecc71', '#3498db', '#e74c3c']
    bars = ax2.barh(metrics, latest_values, color=colors, alpha=0.7)
    ax2.set_xlabel('Percentage', fontweight='bold')
    ax2.set_title('Latest Profitability Metrics (2025)', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='x')
    for i, bar in enumerate(bars):
        width = bar.get_width()
        ax2.text(width + 0.1, bar.get_y() + bar.get_height()/2,
                f'{width:.2f}%', va='center', fontweight='bold')
    
    # 3. Balance Sheet Growth
    ax3 = fig.add_subplot(gs[1, :])
    ax3.plot(df_assets['Year'], df_assets['Total_Assets']/1000, 
             marker='o', linewidth=2.5, markersize=10, label='Total Assets', color='navy')
    ax3.plot(df_assets['Year'], df_assets['Loans_Net']/1000,
             marker='s', linewidth=2.5, markersize=10, label='Loans', color='green')
    ax3.plot(df_liabilities['Year'], df_liabilities['Deposits']/1000,
             marker='^', linewidth=2.5, markersize=10, label='Deposits', color='orange')
    ax3.plot(df_equity['Year'], df_equity['Total_Equity']/1000,
             marker='D', linewidth=2.5, markersize=10, label='Equity', color='red')
    ax3.set_xlabel('Year', fontweight='bold')
    ax3.set_ylabel('Amount (CAD Billions)', fontweight='bold')
    ax3.set_title('Balance Sheet Growth Trends', fontsize=14, fontweight='bold')
    ax3.legend(loc='upper left')
    ax3.grid(True, alpha=0.3)
    
    # 4. Efficiency Analysis
    ax4 = fig.add_subplot(gs[2, 0])
    ax4.plot(df_stats['Year'], df_stats['Efficiency_Ratio_Pct'],
             marker='o', linewidth=2.5, markersize=10, color='red')
    ax4.axhline(y=50, color='green', linestyle='--', linewidth=2, 
                label='Industry Benchmark (50%)', alpha=0.7)
    ax4.set_xlabel('Year', fontweight='bold')
    ax4.set_ylabel('Efficiency Ratio (%)', fontweight='bold')
    ax4.set_title('Operational Efficiency (Lower is Better)', fontsize=14, fontweight='bold')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # 5. Capital Adequacy
    ax5 = fig.add_subplot(gs[2, 1])
    ax5.plot(df_stats['Year'], df_stats['CET1_Ratio_Pct'], 
             marker='o', linewidth=2.5, markersize=10, label='CET1 Ratio', color='darkgreen')
    ax5.plot(df_stats['Year'], df_stats['Tier1_Ratio_Pct'],
             marker='s', linewidth=2.5, markersize=10, label='Tier 1 Ratio', color='blue')
    ax5.axhline(y=10.5, color='red', linestyle='--', linewidth=2,
                label='Regulatory Minimum (10.5%)', alpha=0.7)
    ax5.set_xlabel('Year', fontweight='bold')
    ax5.set_ylabel('Ratio (%)', fontweight='bold')
    ax5.set_title('Capital Adequacy Ratios', fontsize=14, fontweight='bold')
    ax5.legend()
    ax5.grid(True, alpha=0.3)
    
    # 6. Shareholder Returns
    ax6 = fig.add_subplot(gs[2, 2])
    ax6.bar(df_stats['Year'], df_stats['Total_Shareholder_Return_Pct'],
            alpha=0.7, color=['green' if x > 0 else 'red' 
                             for x in df_stats['Total_Shareholder_Return_Pct']])
    ax6.axhline(y=0, color='black', linewidth=1)
    ax6.set_xlabel('Year', fontweight='bold')
    ax6.set_ylabel('Return (%)', fontweight='bold')
    ax6.set_title('Total Shareholder Return', fontsize=14, fontweight='bold')
    ax6.grid(True, alpha=0.3, axis='y')
    
    plt.suptitle('TD BANK GROUP - FINANCIAL PERFORMANCE DASHBOARD', 
                 fontsize=18, fontweight='bold', y=0.995)
    plt.show()


def growth_analysis_visualization(df_income, df_assets, df_equity, df_stats):
    """Comprehensive growth analysis with multiple metrics"""
    
    # Calculate YoY growth
    def yoy_growth(series):
        return series.pct_change(-1) * 100
    
    growth_metrics = pd.DataFrame({
        'Year': df_income['Year'],
        'Revenue_Growth': yoy_growth(df_income['Total_Revenue']),
        'Income_Growth': yoy_growth(df_income['Net_Income']),
        'Assets_Growth': yoy_growth(df_assets['Total_Assets']),
        'Equity_Growth': yoy_growth(df_equity['Total_Equity']),
        'EPS_Growth': yoy_growth(df_stats['EPS_Basic'])
    })
    
    # Calculate CAGR
    def calculate_cagr(start, end, periods):
        return ((end / start) ** (1 / periods) - 1) * 100
    
    periods = 9
    cagr_data = {
        'Revenue': calculate_cagr(df_income.iloc[-1]['Total_Revenue'], 
                                  df_income.iloc[0]['Total_Revenue'], periods),
        'Net Income': calculate_cagr(df_income.iloc[-1]['Net_Income'],
                                      df_income.iloc[0]['Net_Income'], periods),
        'Assets': calculate_cagr(df_assets.iloc[-1]['Total_Assets'],
                                 df_assets.iloc[0]['Total_Assets'], periods),
        'Equity': calculate_cagr(df_equity.iloc[-1]['Total_Equity'],
                                 df_equity.iloc[0]['Total_Equity'], periods),
        'EPS': calculate_cagr(df_stats.iloc[-1]['EPS_Basic'],
                             df_stats.iloc[0]['EPS_Basic'], periods)
    }
    
    # Visualizations
    fig, axes = plt.subplots(2, 2, figsize=(18, 12))
    
    # YoY Growth Trends
    ax1 = axes[0, 0]
    for col in ['Revenue_Growth', 'Income_Growth', 'Assets_Growth', 'Equity_Growth']:
        ax1.plot(growth_metrics['Year'], growth_metrics[col], 
                marker='o', linewidth=2, markersize=8, label=col.replace('_', ' '))
    ax1.axhline(y=0, color='black', linestyle='--', alpha=0.5)
    ax1.set_xlabel('Year', fontweight='bold')
    ax1.set_ylabel('Growth Rate (%)', fontweight='bold')
    ax1.set_title('Year-over-Year Growth Rates', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # CAGR Comparison
    ax2 = axes[0, 1]
    bars = ax2.bar(cagr_data.keys(), cagr_data.values(), 
                   color=['#3498db', '#2ecc71', '#e74c3c', '#f39c12', '#9b59b6'],
                   alpha=0.7, edgecolor='black', linewidth=1.5)
    ax2.set_ylabel('CAGR (%)', fontweight='bold')
    ax2.set_title('Compound Annual Growth Rate (2016-2025)', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='y')
    for bar, (key, value) in zip(bars, cagr_data.items()):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 0.2,
                f'{value:.2f}%', ha='center', va='bottom', fontweight='bold')
    
    # Growth Volatility
    ax3 = axes[1, 0]
    volatility = {
        'Revenue': growth_metrics['Revenue_Growth'].std(),
        'Net Income': growth_metrics['Income_Growth'].std(),
        'Assets': growth_metrics['Assets_Growth'].std(),
        'Equity': growth_metrics['Equity_Growth'].std(),
        'EPS': growth_metrics['EPS_Growth'].std()
    }
    ax3.barh(list(volatility.keys()), list(volatility.values()),
            color='coral', alpha=0.7, edgecolor='black')
    ax3.set_xlabel('Standard Deviation (%)', fontweight='bold')
    ax3.set_title('Growth Volatility Analysis', fontsize=14, fontweight='bold')
    ax3.grid(True, alpha=0.3, axis='x')
    
    # Cumulative Growth
    ax4 = axes[1, 1]
    base_revenue = df_income.iloc[-1]['Total_Revenue']
    base_income = df_income.iloc[-1]['Net_Income']
    cumulative_revenue = [(val / base_revenue - 1) * 100 for val in df_income['Total_Revenue']]
    cumulative_income = [(val / base_income - 1) * 100 for val in df_income['Net_Income']]
    
    ax4.fill_between(df_income['Year'], cumulative_revenue, alpha=0.3, color='blue', label='Revenue')
    ax4.fill_between(df_income['Year'], cumulative_income, alpha=0.3, color='green', label='Net Income')
    ax4.plot(df_income['Year'], cumulative_revenue, 'o-', linewidth=2, markersize=8, color='darkblue')
    ax4.plot(df_income['Year'], cumulative_income, 's-', linewidth=2, markersize=8, color='darkgreen')
    ax4.axhline(y=0, color='black', linestyle='--', alpha=0.5)
    ax4.set_xlabel('Year', fontweight='bold')
    ax4.set_ylabel('Cumulative Growth (%)', fontweight='bold')
    ax4.set_title('Cumulative Growth from 2016 Baseline', fontsize=14, fontweight='bold')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    print("\n" + "="*80)
    print("COMPOUND ANNUAL GROWTH RATES (CAGR) 2016-2025")
    print("="*80)
    for key, value in cagr_data.items():
        print(f"{key:.<30} {value:>8.2f}%")
    
    return growth_metrics, cagr_data


# ============================================================================
# PART 4: MACHINE LEARNING
# ============================================================================

def pca_analysis(df_income, df_assets, df_liabilities, df_equity, df_stats):
    """Apply PCA to understand key drivers of performance"""
    
    # Prepare data
    features = pd.DataFrame({
        'Total_Revenue': df_income['Total_Revenue'],
        'Net_Income': df_income['Net_Income'],
        'Total_Assets': df_assets['Total_Assets'],
        'Loans': df_assets['Loans_Net'],
        'Deposits': df_liabilities['Deposits'],
        'Equity': df_equity['Total_Equity'],
        'ROE': df_stats['ROE_Pct'],
        'Efficiency_Ratio': df_stats['Efficiency_Ratio_Pct'],
        'CET1_Ratio': df_stats['CET1_Ratio_Pct'],
        'NIM': df_stats['Net_Interest_Margin_Pct']
    })
    
    # Standardize features
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)
    
    # Apply PCA
    pca = PCA()
    principal_components = pca.fit_transform(features_scaled)
    
    # Explained variance
    explained_var = pca.explained_variance_ratio_
    cumulative_var = np.cumsum(explained_var)
    
    # Visualizations
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Scree plot
    axes[0].bar(range(1, len(explained_var)+1), explained_var * 100,
               alpha=0.7, color='steelblue', edgecolor='black')
    axes[0].plot(range(1, len(explained_var)+1), explained_var * 100,
                'ro-', linewidth=2, markersize=8)
    axes[0].set_xlabel('Principal Component', fontweight='bold')
    axes[0].set_ylabel('Variance Explained (%)', fontweight='bold')
    axes[0].set_title('Scree Plot', fontsize=14, fontweight='bold')
    axes[0].grid(True, alpha=0.3)
    
    # Cumulative variance
    axes[1].plot(range(1, len(cumulative_var)+1), cumulative_var * 100,
                'go-', linewidth=2.5, markersize=10)
    axes[1].axhline(y=95, color='red', linestyle='--', linewidth=2,
                   label='95% Threshold')
    axes[1].set_xlabel('Number of Components', fontweight='bold')
    axes[1].set_ylabel('Cumulative Variance Explained (%)', fontweight='bold')
    axes[1].set_title('Cumulative Variance Explained', fontsize=14, fontweight='bold')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    # Component loadings heatmap
    loadings = pca.components_[:4, :]
    im = axes[2].imshow(loadings, cmap='RdBu_r', aspect='auto', vmin=-1, vmax=1)
    axes[2].set_xticks(range(len(features.columns)))
    axes[2].set_xticklabels(features.columns, rotation=45, ha='right')
    axes[2].set_yticks(range(4))
    axes[2].set_yticklabels([f'PC{i+1}' for i in range(4)])
    axes[2].set_title('Component Loadings (First 4 PCs)', fontsize=14, fontweight='bold')
    plt.colorbar(im, ax=axes[2])
    
    plt.tight_layout()
    plt.show()
    
    # Print results
    print("\n" + "="*80)
    print("PRINCIPAL COMPONENT ANALYSIS RESULTS")
    print("="*80)
    for i, (var, cum_var) in enumerate(zip(explained_var, cumulative_var)):
        print(f"PC{i+1}: {var*100:6.2f}% variance (Cumulative: {cum_var*100:6.2f}%)")
    
    print("\n" + "="*80)
    print("FEATURE LOADINGS ON FIRST 3 PRINCIPAL COMPONENTS")
    print("="*80)
    loadings_df = pd.DataFrame(
        pca.components_[:3, :].T,
        columns=['PC1', 'PC2', 'PC3'],
        index=features.columns
    )
    print(loadings_df.round(3))
    
    return pca, features_scaled


def clustering_analysis(df_income, df_assets, df_stats):
    """Cluster years based on financial characteristics"""
    
    # Prepare features
    cluster_features = pd.DataFrame({
        'Revenue_Growth': df_income['Total_Revenue'].pct_change(-1) * 100,
        'Income_Growth': df_income['Net_Income'].pct_change(-1) * 100,
        'ROE': df_stats['ROE_Pct'],
        'Efficiency': df_stats['Efficiency_Ratio_Pct'],
        'Asset_Growth': df_assets['Total_Assets'].pct_change(-1) * 100
    }).fillna(0)
    
    # Standardize
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(cluster_features)
    
    # Elbow method
    inertias = []
    K_range = range(2, 8)
    
    for k in K_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(features_scaled)
        inertias.append(kmeans.inertia_)
    
    # Apply optimal K-means (k=3)
    optimal_k = 3
    kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(features_scaled)
    
    # Visualizations
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Elbow plot
    axes[0].plot(K_range, inertias, 'bo-', linewidth=2, markersize=10)
    axes[0].set_xlabel('Number of Clusters (k)', fontweight='bold')
    axes[0].set_ylabel('Inertia', fontweight='bold')
    axes[0].set_title('Elbow Method for Optimal k', fontsize=14, fontweight='bold')
    axes[0].grid(True, alpha=0.3)
    axes[0].axvline(x=optimal_k, color='red', linestyle='--', linewidth=2,
                   label=f'Optimal k={optimal_k}')
    axes[0].legend()
    
    # Cluster visualization (2D projection)
    pca_2d = PCA(n_components=2)
    features_2d = pca_2d.fit_transform(features_scaled)
    
    scatter = axes[1].scatter(features_2d[:, 0], features_2d[:, 1],
                             c=clusters, cmap='viridis', s=200, alpha=0.6,
                             edgecolors='black', linewidth=2)
    
    for i, year in enumerate(df_income['Year']):
        axes[1].annotate(str(year), (features_2d[i, 0], features_2d[i, 1]),
                        fontsize=10, fontweight='bold', ha='center')
    
    axes[1].set_xlabel(f'PC1 ({pca_2d.explained_variance_ratio_[0]*100:.1f}% var)',
                      fontweight='bold')
    axes[1].set_ylabel(f'PC2 ({pca_2d.explained_variance_ratio_[1]*100:.1f}% var)',
                      fontweight='bold')
    axes[1].set_title('Year Clustering (K-Means)', fontsize=14, fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    plt.colorbar(scatter, ax=axes[1], label='Cluster')
    
    plt.tight_layout()
    plt.show()
    
    # Cluster characteristics
    cluster_features['Cluster'] = clusters
    cluster_features['Year'] = df_income['Year'].values
    
    print("\n" + "="*80)
    print("CLUSTER ANALYSIS RESULTS")
    print("="*80)
    
    for cluster_id in range(optimal_k):
        cluster_data = cluster_features[cluster_features['Cluster'] == cluster_id]
        print(f"\nCluster {cluster_id}:")
        print(f"Years: {list(cluster_data['Year'].values)}")
        print(f"Characteristics:")
        print(cluster_data.drop(['Cluster', 'Year'], axis=1).mean().round(2))
    
    return clusters


def predictive_modeling(df_income, df_assets, df_liabilities, df_equity, df_stats):
    """Build and compare regression models for key metrics"""
    
    # Prepare features and target
    X_features = pd.DataFrame({
        'Total_Assets': df_assets['Total_Assets'],
        'Loans': df_assets['Loans_Net'],
        'Deposits': df_liabilities['Deposits'],
        'Equity': df_equity['Total_Equity'],
        'Net_Interest_Income': df_income['Net_Interest_Income'],
        'Non_Interest_Income': df_income['Non_Interest_Income'],
        'Efficiency_Ratio': df_stats['Efficiency_Ratio_Pct'],
        'CET1_Ratio': df_stats['CET1_Ratio_Pct']
    })
    
    y_target = df_income['Net_Income'].values
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X_features, y_target, test_size=0.2, random_state=42
    )
    
    # Standardize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Initialize models
    models = {
        'Linear Regression': LinearRegression(),
        'Ridge Regression': Ridge(alpha=1.0),
        'Lasso Regression': Lasso(alpha=0.1),
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
        'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42)
    }
    
    results = {}
    predictions = {}
    
    # Train and evaluate models
    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        
        y_pred_train = model.predict(X_train_scaled)
        y_pred_test = model.predict(X_test_scaled)
        predictions[name] = y_pred_test
        
        train_r2 = r2_score(y_train, y_pred_train)
        test_r2 = r2_score(y_test, y_pred_test)
        test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
        test_mae = mean_absolute_error(y_test, y_pred_test)
        
        cv_scores = cross_val_score(model, X_train_scaled, y_train, 
                                     cv=3, scoring='r2')
        
        results[name] = {
            'Train R²': train_r2,
            'Test R²': test_r2,
            'CV R² Mean': cv_scores.mean(),
            'CV R² Std': cv_scores.std(),
            'RMSE': test_rmse,
            'MAE': test_mae
        }
    
    results_df = pd.DataFrame(results).T
    
    # Visualizations
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Model comparison - R²
    ax1 = axes[0, 0]
    x_pos = np.arange(len(results_df))
    ax1.bar(x_pos - 0.2, results_df['Train R²'], 0.4, label='Train R²', 
            alpha=0.7, color='steelblue')
    ax1.bar(x_pos + 0.2, results_df['Test R²'], 0.4, label='Test R²',
            alpha=0.7, color='orange')
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(results_df.index, rotation=45, ha='right')
    ax1.set_ylabel('R² Score', fontweight='bold')
    ax1.set_title('Model Performance Comparison (R²)', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Model comparison - Error
    ax2 = axes[0, 1]
    ax2.bar(x_pos - 0.2, results_df['RMSE'], 0.4, label='RMSE',
            alpha=0.7, color='red')
    ax2.bar(x_pos + 0.2, results_df['MAE'], 0.4, label='MAE',
            alpha=0.7, color='purple')
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(results_df.index, rotation=45, ha='right')
    ax2.set_ylabel('Error', fontweight='bold')
    ax2.set_title('Model Error Comparison', fontsize=14, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis='y')
    
    # Prediction vs Actual
    best_model_name = results_df['Test R²'].idxmax()
    ax3 = axes[1, 0]
    ax3.scatter(y_test, predictions[best_model_name], s=200, alpha=0.6,
               edgecolors='black', linewidth=2, color='green')
    ax3.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()],
            'r--', linewidth=2, label='Perfect Prediction')
    ax3.set_xlabel('Actual Net Income', fontweight='bold')
    ax3.set_ylabel('Predicted Net Income', fontweight='bold')
    ax3.set_title(f'Prediction vs Actual ({best_model_name})', 
                 fontsize=14, fontweight='bold')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Feature Importance
    ax4 = axes[1, 1]
    rf_model = models['Random Forest']
    feature_importance = pd.DataFrame({
        'Feature': X_features.columns,
        'Importance': rf_model.feature_importances_
    }).sort_values('Importance', ascending=True)
    
    ax4.barh(feature_importance['Feature'], feature_importance['Importance'],
            alpha=0.7, color='darkgreen', edgecolor='black')
    ax4.set_xlabel('Importance Score', fontweight='bold')
    ax4.set_title('Feature Importance (Random Forest)', fontsize=14, fontweight='bold')
    ax4.grid(True, alpha=0.3, axis='x')
    
    plt.tight_layout()
    plt.show()
    
    print("\n" + "="*80)
    print("PREDICTIVE MODELING RESULTS")
    print("="*80)
    print(results_df.round(4))
    print(f"\n🏆 Best Model: {best_model_name} (Test R² = {results_df.loc[best_model_name, 'Test R²']:.4f})")
    
    return models, results_df, scaler


# ============================================================================
# PART 5: SUBSIDIARIES ANALYSIS
# ============================================================================

def subsidiaries_geographic_analysis(df_subsidiaries, df_sub_summary, df_sub_country):
    """Analyze TD Bank's global footprint"""
    
    fig, axes = plt.subplots(2, 2, figsize=(18, 12))
    
    # Regional distribution (count)
    ax1 = axes[0, 0]
    region_counts = df_subsidiaries['Region'].value_counts()
    colors = ['#3498db', '#e74c3c']
    explode = (0.05, 0)
    ax1.pie(region_counts.values, labels=region_counts.index, autopct='%1.1f%%',
           startangle=90, colors=colors, explode=explode,
           textprops={'fontsize': 12, 'fontweight': 'bold'},
           wedgeprops={'edgecolor': 'black', 'linewidth': 2})
    ax1.set_title('Subsidiaries by Region (Count)', fontsize=14, fontweight='bold')
    
    # Regional distribution (value)
    ax2 = axes[0, 1]
    region_values = df_subsidiaries.groupby('Region')['Carrying_Value_CAD_Millions'].sum()
    ax2.pie(region_values.values, labels=region_values.index, autopct='%1.1f%%',
           startangle=90, colors=colors, explode=explode,
           textprops={'fontsize': 12, 'fontweight': 'bold'},
           wedgeprops={'edgecolor': 'black', 'linewidth': 2})
    ax2.set_title('Carrying Value by Region', fontsize=14, fontweight='bold')
    
    # Country distribution
    ax3 = axes[1, 0]
    top_countries = df_sub_country.nlargest(10, 'Number_of_Subsidiaries')
    ax3.barh(top_countries['Country'], top_countries['Number_of_Subsidiaries'],
            alpha=0.7, color='steelblue', edgecolor='black', linewidth=1.5)
    ax3.set_xlabel('Number of Subsidiaries', fontweight='bold')
    ax3.set_title('Top 10 Countries by Subsidiary Count', fontsize=14, fontweight='bold')
    ax3.grid(True, alpha=0.3, axis='x')
    ax3.invert_yaxis()
    
    # Country by value
    ax4 = axes[1, 1]
    top_value_countries = df_sub_country.nlargest(10, 'Total_Carrying_Value_CAD_Millions')
    bars = ax4.barh(top_value_countries['Country'], 
                    top_value_countries['Total_Carrying_Value_CAD_Millions'],
                    alpha=0.7, color='darkgreen', edgecolor='black', linewidth=1.5)
    ax4.set_xlabel('Carrying Value (CAD Millions)', fontweight='bold')
    ax4.set_title('Top 10 Countries by Carrying Value', fontsize=14, fontweight='bold')
    ax4.grid(True, alpha=0.3, axis='x')
    ax4.invert_yaxis()
    
    for bar in bars:
        width = bar.get_width()
        ax4.text(width + 500, bar.get_y() + bar.get_height()/2,
                f'${width:,.0f}M', va='center', fontweight='bold', fontsize=9)
    
    plt.suptitle('TD BANK GLOBAL FOOTPRINT ANALYSIS', fontsize=16, fontweight='bold', y=1.00)
    plt.tight_layout()
    plt.show()
    
    print("\n" + "="*80)
    print("GEOGRAPHIC DISTRIBUTION SUMMARY")
    print("="*80)
    print(f"\nTotal Countries: {df_subsidiaries['Country'].nunique()}")
    print(f"Total Subsidiaries: {len(df_subsidiaries)}")
    print(f"Total Carrying Value: ${df_subsidiaries['Carrying_Value_CAD_Millions'].sum():,.0f}M CAD")
    print(f"\nRegional Breakdown:")
    print(df_sub_summary.to_string(index=False))


# ============================================================================
# PART 6: EXECUTIVE SUMMARY
# ============================================================================

def generate_executive_summary(df_income, df_assets, df_equity, df_stats, 
                               df_subsidiaries, model_results):
    """Create detailed summary of all analyses"""
    
    print("\n" + "="*100)
    print(" " * 30 + "TD BANK GROUP - EXECUTIVE SUMMARY")
    print(" " * 25 + "Comprehensive Data Science Analysis (2016-2025)")
    print("="*100)
    
    # Financial Performance
    print("\n" + "─"*100)
    print("📊 FINANCIAL PERFORMANCE HIGHLIGHTS")
    print("─"*100)
    
    revenue_2025 = df_income.iloc[0]['Total_Revenue']
    revenue_2016 = df_income.iloc[-1]['Total_Revenue']
    revenue_growth = ((revenue_2025 / revenue_2016) - 1) * 100
    
    income_2025 = df_income.iloc[0]['Net_Income']
    income_2016 = df_income.iloc[-1]['Net_Income']
    income_growth = ((income_2025 / income_2016) - 1) * 100
    
    print(f"\n💰 Revenue:")
    print(f"   2025: ${revenue_2025/1000:.1f}B CAD  |  2016: ${revenue_2016/1000:.1f}B CAD")
    print(f"   10-Year Growth: {revenue_growth:.1f}% (CAGR: {((revenue_2025/revenue_2016)**(1/9)-1)*100:.2f}%)")
    
    print(f"\n💵 Net Income:")
    print(f"   2025: ${income_2025/1000:.1f}B CAD  |  2016: ${income_2016/1000:.1f}B CAD")
    print(f"   10-Year Growth: {income_growth:.1f}% (CAGR: {((income_2025/income_2016)**(1/9)-1)*100:.2f}%)")
    
    print(f"\n📈 Profitability Metrics (2025):")
    print(f"   ROE: {df_stats.iloc[0]['ROE_Pct']:.1f}%")
    print(f"   ROA: {df_stats.iloc[0]['ROA_CET1_Pct']:.2f}%")
    print(f"   Net Interest Margin: {df_stats.iloc[0]['Net_Interest_Margin_Pct']:.2f}%")
    print(f"   Efficiency Ratio: {df_stats.iloc[0]['Efficiency_Ratio_Pct']:.1f}%")
    
    # Balance Sheet
    print("\n" + "─"*100)
    print("🏦 BALANCE SHEET STRENGTH")
    print("─"*100)
    
    assets_2025 = df_assets.iloc[0]['Total_Assets']
    assets_2016 = df_assets.iloc[-1]['Total_Assets']
    
    print(f"\n📊 Total Assets:")
    print(f"   2025: ${assets_2025/1000:.1f}B CAD  |  2016: ${assets_2016/1000:.1f}B CAD")
    print(f"   Growth: {((assets_2025/assets_2016)-1)*100:.1f}%")
    
    print(f"\n💪 Capital Ratios (2025):")
    print(f"   CET1 Ratio: {df_stats.iloc[0]['CET1_Ratio_Pct']:.1f}%")
    print(f"   Tier 1 Ratio: {df_stats.iloc[0]['Tier1_Ratio_Pct']:.1f}%")
    print(f"   Total Capital Ratio: {df_stats.iloc[0]['Total_Capital_Ratio_Pct']:.1f}%")
    
    # Subsidiaries
    print("\n" + "─"*100)
    print("🌍 GLOBAL FOOTPRINT")
    print("─"*100)
    
    print(f"\n🏢 Subsidiaries:")
    print(f"   Total Entities: {len(df_subsidiaries)}")
    print(f"   Countries: {df_subsidiaries['Country'].nunique()}")
    print(f"   Total Carrying Value: ${df_subsidiaries['Carrying_Value_CAD_Millions'].sum():,.0f}M CAD")
    
    # ML Insights
    print("\n" + "─"*100)
    print("🤖 MACHINE LEARNING INSIGHTS")
    print("─"*100)
    
    print(f"\n🎯 Predictive Model Performance:")
    print(f"   Best Model: {model_results['Test R²'].idxmax()}")
    print(f"   R² Score: {model_results['Test R²'].max():.4f}")
    
    print("\n" + "="*100 + "\n")


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main execution function - run complete analysis"""
    
    print("\n" + "="*100)
    print("TD BANK GROUP - DATA SCIENCE ANALYSIS")
    print("="*100)
    
    # Load data
    print("\n📥 LOADING DATA...")
    (df_assets, df_liabilities, df_equity, df_income, df_stats,
     df_subsidiaries, df_sub_summary, df_sub_country) = load_all_data()
    
    # EDA
    print("\n🔍 PERFORMING EXPLORATORY DATA ANALYSIS...")
    stats_summary = statistical_summary(df_income, df_assets, df_equity, df_stats)
    
    # Distributions
    print("\n📊 ANALYZING DISTRIBUTIONS...")
    analyze_distribution(df_income['Net_Income'].values, 'Net Income')
    
    # Correlations
    print("\n🔗 CALCULATING CORRELATIONS...")
    corr_matrix = correlation_analysis(df_income, df_assets, df_liabilities, df_equity, df_stats)
    
    # Time series
    print("\n📈 PERFORMING TIME SERIES ANALYSIS...")
    time_series_analysis(df_income['Total_Revenue'], 'Total Revenue')
    
    # Visualizations
    print("\n🎨 CREATING DASHBOARDS...")
    create_financial_dashboard(df_income, df_assets, df_liabilities, df_equity, df_stats)
    growth_metrics, cagr_data = growth_analysis_visualization(df_income, df_assets, df_equity, df_stats)
    
    # Machine Learning
    print("\n🤖 RUNNING MACHINE LEARNING MODELS...")
    pca_model, scaled_features = pca_analysis(df_income, df_assets, df_liabilities, df_equity, df_stats)
    clusters = clustering_analysis(df_income, df_assets, df_stats)
    models, model_results, scaler = predictive_modeling(df_income, df_assets, df_liabilities, df_equity, df_stats)
    
    # Subsidiaries
    print("\n🏢 ANALYZING SUBSIDIARIES...")
    subsidiaries_geographic_analysis(df_subsidiaries, df_sub_summary, df_sub_country)
    
    # Summary
    print("\n📝 GENERATING EXECUTIVE SUMMARY...")
    generate_executive_summary(df_income, df_assets, df_equity, df_stats,
                              df_subsidiaries, model_results)
    
    print("\n✅ ANALYSIS COMPLETE!")
    print("="*100 + "\n")


# Run the complete analysis
if __name__ == "__main__":
    main()
