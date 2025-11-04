import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np

class Visualizer:
    """Create visualizations for EDA and model results"""
    
    def __init__(self, style='seaborn-v0_8-darkgrid'):
        plt.style.use('default')
        sns.set_palette("husl")
        
    def plot_distribution(self, data, column, figsize=(10, 6)):
        """Plot distribution of a variable"""
        fig, axes = plt.subplots(1, 2, figsize=figsize)
        
        # Histogram
        axes[0].hist(data[column], bins=50, edgecolor='black', alpha=0.7)
        axes[0].set_title(f'Distribution of {column}')
        axes[0].set_xlabel(column)
        axes[0].set_ylabel('Frequency')
        
        # Box plot
        axes[1].boxplot(data[column])
        axes[1].set_title(f'Box Plot of {column}')
        axes[1].set_ylabel(column)
        
        plt.tight_layout()
        return fig
    
    def plot_correlation_matrix(self, data, figsize=(12, 10)):
        """Plot correlation matrix"""
        numeric_data = data.select_dtypes(include=[np.number])
        corr_matrix = numeric_data.corr()
        
        fig, ax = plt.subplots(figsize=figsize)
        sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
                   center=0, ax=ax, cbar_kws={'shrink': 0.8})
        ax.set_title('Correlation Matrix')
        plt.tight_layout()
        
        return fig
    
    def plot_scatter(self, data, x_col, y_col, hue_col=None, figsize=(10, 6)):
        """Create scatter plot"""
        fig, ax = plt.subplots(figsize=figsize)
        
        if hue_col:
            for category in data[hue_col].unique():
                subset = data[data[hue_col] == category]
                ax.scatter(subset[x_col], subset[y_col], label=category, alpha=0.6)
            ax.legend()
        else:
            ax.scatter(data[x_col], data[y_col], alpha=0.6)
        
        ax.set_xlabel(x_col)
        ax.set_ylabel(y_col)
        ax.set_title(f'{y_col} vs {x_col}')
        plt.tight_layout()
        
        return fig
    
    def plot_feature_importance(self, feature_importance_df, top_n=20, figsize=(10, 8)):
        """Plot feature importance"""
        top_features = feature_importance_df.head(top_n)
        
        fig, ax = plt.subplots(figsize=figsize)
        ax.barh(top_features['feature'], top_features['importance'])
        ax.set_xlabel('Importance')
        ax.set_title(f'Top {top_n} Feature Importances')
        ax.invert_yaxis()
        plt.tight_layout()
        
        return fig
    
    def plot_actual_vs_predicted(self, y_true, y_pred, model_name='Model', figsize=(10, 6)):
        """Plot actual vs predicted values"""
        fig, ax = plt.subplots(figsize=figsize)
        
        ax.scatter(y_true, y_pred, alpha=0.5)
        
        # Perfect prediction line
        min_val = min(y_true.min(), y_pred.min())
        max_val = max(y_true.max(), y_pred.max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')
        
        ax.set_xlabel('Actual Price')
        ax.set_ylabel('Predicted Price')
        ax.set_title(f'{model_name}: Actual vs Predicted')
        ax.legend()
        plt.tight_layout()
        
        return fig
    
    def plot_residuals(self, y_true, y_pred, figsize=(10, 6)):
        """Plot residuals"""
        residuals = y_true - y_pred
        
        fig, axes = plt.subplots(1, 2, figsize=figsize)
        
        # Residuals vs Predicted
        axes[0].scatter(y_pred, residuals, alpha=0.5)
        axes[0].axhline(y=0, color='r', linestyle='--')
        axes[0].set_xlabel('Predicted Values')
        axes[0].set_ylabel('Residuals')
        axes[0].set_title('Residual Plot')
        
        # Histogram of residuals
        axes[1].hist(residuals, bins=50, edgecolor='black', alpha=0.7)
        axes[1].set_xlabel('Residuals')
        axes[1].set_ylabel('Frequency')
        axes[1].set_title('Distribution of Residuals')
        
        plt.tight_layout()
        return fig
    
    def plot_model_comparison(self, metrics_dict, figsize=(12, 6)):
        """Compare multiple models"""
        models = list(metrics_dict.keys())
        metrics = ['R2', 'RMSE', 'MAE']
        
        fig, axes = plt.subplots(1, len(metrics), figsize=figsize)
        
        for idx, metric in enumerate(metrics):
            values = [metrics_dict[model][metric] for model in models]
            axes[idx].bar(models, values)
            axes[idx].set_title(f'{metric} Comparison')
            axes[idx].set_ylabel(metric)
            axes[idx].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        return fig
    
    def create_interactive_map(self, data, lat_col='lat', long_col='long', 
                              price_col='price', hover_data=None):
        """Create interactive map using plotly"""
        fig = px.scatter_mapbox(
            data,
            lat=lat_col,
            lon=long_col,
            color=price_col,
            size=price_col,
            hover_data=hover_data,
            color_continuous_scale=px.colors.sequential.Viridis,
            zoom=10,
            height=600
        )
        
        fig.update_layout(mapbox_style="open-street-map")
        fig.update_layout(margin={"r":0,"t":0,"l":0,"b":0})
        
        return fig
