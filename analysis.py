
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np

def generate_charts(df):
    charts = []
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    
    # 1. Histograms for numeric columns
    for col in numeric_cols:
        fig = px.histogram(df, x=col, title=f"Distribution of {col}", nbins=30)
        fig.update_layout(height=400, showlegend=False)
        charts.append({"type": "Histogram", "title": f"Distribution of {col}", "html": fig.to_html(full_html=False)})
    
    # 2. Box plots for numeric columns
    if len(numeric_cols) > 0:
        fig = go.Figure()
        for col in numeric_cols[:10]:  # Limit to first 10 to avoid clutter
            fig.add_trace(go.Box(y=df[col], name=col))
        fig.update_layout(title="Box Plots - Outlier Detection", height=500, yaxis_title="Value")
        charts.append({"type": "Box Plot", "title": "Outlier Detection", "html": fig.to_html(full_html=False)})
    
    # 3. Correlation Heatmap
    if len(numeric_cols) > 1:
        corr_matrix = df[numeric_cols].corr()
        fig = px.imshow(
            corr_matrix,
            labels=dict(x="Columns", y="Columns", color="Correlation"),
            x=corr_matrix.columns,
            y=corr_matrix.columns,
            color_continuous_scale="RdBu",
            aspect="auto",
            title="Correlation Heatmap"
        )
        fig.update_layout(height=600)
        charts.append({"type": "Heatmap", "title": "Correlation Matrix", "html": fig.to_html(full_html=False)})
    
    # 4. Scatter plots for pairs of numeric columns
    if len(numeric_cols) >= 2:
        # Create scatter plots for first few pairs (limit to avoid too many charts)
        pairs_created = 0
        max_pairs = 3
        for i in range(len(numeric_cols)):
            if pairs_created >= max_pairs:
                break
            for j in range(i+1, len(numeric_cols)):
                if pairs_created >= max_pairs:
                    break
                col1, col2 = numeric_cols[i], numeric_cols[j]
                fig = px.scatter(df, x=col1, y=col2, title=f"{col1} vs {col2}")
                fig.update_layout(height=400)
                charts.append({"type": "Scatter Plot", "title": f"{col1} vs {col2}", "html": fig.to_html(full_html=False)})
                pairs_created += 1
    
    # 5. Bar charts for categorical columns
    for col in categorical_cols[:5]:  # Limit to first 5
        value_counts = df[col].value_counts().head(20)  # Top 20 values
        fig = px.bar(x=value_counts.index, y=value_counts.values, title=f"Top Values in {col}")
        fig.update_layout(xaxis_title=col, yaxis_title="Count", height=400)
        charts.append({"type": "Bar Chart", "title": f"Top Values in {col}", "html": fig.to_html(full_html=False)})
    
    # 6. Pie charts for categorical columns with few unique values
    for col in categorical_cols[:3]:
        if df[col].nunique() <= 10:
            value_counts = df[col].value_counts()
            fig = px.pie(values=value_counts.values, names=value_counts.index, title=f"Distribution of {col}")
            fig.update_layout(height=400)
            charts.append({"type": "Pie Chart", "title": f"Distribution of {col}", "html": fig.to_html(full_html=False)})
    
    # 7. Time series if date column exists
    date_cols = df.select_dtypes(include=['datetime64']).columns.tolist()
    if len(date_cols) > 0 and len(numeric_cols) > 0:
        date_col = date_cols[0]
        numeric_col = numeric_cols[0]
        df_sorted = df.sort_values(date_col)
        fig = px.line(df_sorted, x=date_col, y=numeric_col, title=f"{numeric_col} Over Time")
        fig.update_layout(height=400)
        charts.append({"type": "Time Series", "title": f"{numeric_col} Over Time", "html": fig.to_html(full_html=False)})
    
    return charts

def summary(df):
    numeric_cols = df.select_dtypes(include="number").columns
    categorical_cols = df.select_dtypes(include=["object", "category"]).columns
    
    # Format missing values with percentages
    missing_dict = df.isnull().sum().to_dict()
    missing_with_pct = {}
    total_rows = df.shape[0]
    for col, count in missing_dict.items():
        if count > 0:
            missing_with_pct[col] = {
                "count": count,
                "percentage": round((count / total_rows) * 100, 1)
            }
    
    # Basic info
    info = {
        "rows": df.shape[0],
        "rows_formatted": f"{df.shape[0]:,}",
        "columns": df.shape[1],
        "missing": missing_dict,
        "missing_with_pct": missing_with_pct,
        "total_missing": df.isnull().sum().sum(),
        "total_missing_formatted": f"{df.isnull().sum().sum():,}",
        "memory_usage": df.memory_usage(deep=True).sum(),
        "memory_usage_mb": round(df.memory_usage(deep=True).sum() / 1024 / 1024, 2),
        "column_names": df.columns.tolist(),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "numeric_columns": list(numeric_cols),
        "categorical_columns": list(categorical_cols),
    }
    
    # Statistics for numeric columns (format numbers)
    if len(numeric_cols) > 0:
        stats_raw = df[numeric_cols].describe().to_dict()
        stats_formatted = {}
        for col in numeric_cols:
            stats_formatted[col] = {
                "count": round(stats_raw[col].get("count", 0), 2),
                "mean": round(stats_raw[col].get("mean", 0), 2),
                "std": round(stats_raw[col].get("std", 0), 2),
                "min": round(stats_raw[col].get("min", 0), 2),
                "25%": round(stats_raw[col].get("25%", 0), 2),
                "50%": round(stats_raw[col].get("50%", 0), 2),
                "75%": round(stats_raw[col].get("75%", 0), 2),
                "max": round(stats_raw[col].get("max", 0), 2),
            }
        info["numeric_stats"] = stats_formatted
    
    # Statistics for categorical columns
    if len(categorical_cols) > 0:
        cat_stats = {}
        for col in categorical_cols[:10]:  # Limit to first 10 to avoid too much data
            mode_result = df[col].mode()
            value_counts = df[col].value_counts()
            cat_stats[col] = {
                "unique": df[col].nunique(),
                "top": mode_result.iloc[0] if len(mode_result) > 0 else None,
                "freq": value_counts.iloc[0] if len(value_counts) > 0 else 0,
                "freq_pct": round((value_counts.iloc[0] / total_rows * 100), 1) if len(value_counts) > 0 else 0
            }
        info["categorical_stats"] = cat_stats
    
    return info

def ai_data_analysis(df, model_name=None):
    """Use AI to understand and analyze the data"""
    try:
        from llm_insights import get_ollama_client, normalize_host
        import os
        
        # Get summary for AI analysis
        summ = summary(df)
        
        # Prepare comprehensive data summary for AI
        data_summary = f"""
        Dataset Overview:
        - Rows: {summ['rows']:,}
        - Columns: {summ['columns']}
        - Numeric Columns: {', '.join(summ['numeric_columns']) if summ['numeric_columns'] else 'None'}
        - Categorical Columns: {', '.join(summ['categorical_columns']) if summ['categorical_columns'] else 'None'}
        - Missing Values: {summ['total_missing']:,}
        
        Column Names: {', '.join(summ['column_names'])}
        
        Data Types:
        {chr(10).join([f"  - {col}: {dtype}" for col, dtype in summ['dtypes'].items()])}
        """
        
        if summ.get('numeric_stats'):
            data_summary += "\n\nNumeric Statistics:\n"
            for col, stats in summ['numeric_stats'].items():
                data_summary += f"  {col}: mean={stats['mean']}, std={stats['std']}, min={stats['min']}, max={stats['max']}\n"
        
        if summ.get('categorical_stats'):
            data_summary += "\n\nCategorical Statistics:\n"
            for col, stats in summ['categorical_stats'].items():
                data_summary += f"  {col}: {stats['unique']} unique values, most common: {stats['top']} ({stats['freq_pct']}%)\n"
        
        # Sample data preview (limit to avoid timeout)
        preview_rows = df.head(3).to_string()
        if len(preview_rows) > 1000:
            preview_rows = preview_rows[:1000] + "... (truncated)"
        data_summary += f"\n\nFirst few rows preview:\n{preview_rows}"
        
        client = get_ollama_client()
        if not client:
            return "⚠️ Ollama is not available. Please ensure Ollama is running."
        
        prompt = f"""
        You are an expert data analyst. Analyze this dataset and provide:
        1. What type of data is this? (e.g., sales data, customer data, scientific data, etc.)
        2. Key patterns and trends you notice
        3. Potential relationships between variables
        4. Data quality assessment
        5. Recommendations for further analysis
        6. What types of visualizations would be most useful for this data
        
        Dataset Information:
        {data_summary}
        
        Provide a comprehensive but concise analysis.
        """
        
        # Get model
        if not model_name:
            models_response = client.list()
            available_models = [model.model for model in models_response.models if model.model]
            if available_models:
                model_name = available_models[0]
            else:
                return "⚠️ No models available in Ollama."
        
        response = client.chat(
            model=model_name,
            messages=[{"role": "user", "content": prompt}]
        )
        
        return response.message.content
        
    except Exception as e:
        return f"⚠️ Error in AI analysis: {str(e)}. Analysis will continue with standard methods."
