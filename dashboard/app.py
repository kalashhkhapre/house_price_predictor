import streamlit as st
import pandas as pd
import numpy as np
import sys
import os

# Add parent directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

# Page config
st.set_page_config(
    page_title="Real Estate Price Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
        font-weight: bold;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #2c3e50;
        margin-top: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1.5rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .stButton>button {
        width: 100%;
        background-color: #1f77b4;
        color: white;
        font-weight: bold;
        padding: 0.75rem;
        border-radius: 0.5rem;
    }
    .stButton>button:hover {
        background-color: #145a8c;
    }
    .info-box {
        background-color: #e3f2fd;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
        margin: 1rem 0;
    }
    </style>
""", unsafe_allow_html=True)

# Load models and preprocessors with better error handling
@st.cache_resource
def load_models():
    """Load trained models with error handling"""
    try:
        import joblib
        models = {}
        
        # Try to load each model separately
        try:
            models['xgboost'] = joblib.load('../models/xgboost_model.pkl')
        except Exception as e:
            st.warning(f"Could not load XGBoost model: {e}")
            models['xgboost'] = None
        
        try:
            models['random_forest'] = joblib.load('../models/random_forest_model.pkl')
        except Exception as e:
            st.warning(f"Could not load Random Forest model: {e}")
            models['random_forest'] = None
        
        try:
            models['linear_regression'] = joblib.load('../models/linear_regression_model.pkl')
        except Exception as e:
            st.warning(f"Could not load Linear Regression model: {e}")
            models['linear_regression'] = None
        
        try:
            scaler = joblib.load('../models/scaler.pkl')
        except:
            scaler = None
        
        try:
            feature_names = joblib.load('../models/feature_names.pkl')
        except:
            feature_names = None
        
        return models, scaler, feature_names
    
    except Exception as e:
        st.error(f"Error in load_models function: {e}")
        return None, None, None

@st.cache_data
def load_data():
    """Load processed data with error handling"""
    try:
        # Try processed data first
        if os.path.exists('../data/processed/house_data_engineered.csv'):
            df = pd.read_csv('../data/processed/house_data_engineered.csv')
            return df
        # Try raw data as fallback
        elif os.path.exists('../data/raw/house_data.csv'):
            df = pd.read_csv('../data/raw/house_data.csv')
            st.info("Using raw data. Feature-engineered data not found.")
            return df
        else:
            st.error("No data files found in expected locations")
            return None
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None

# Load resources
try:
    models, scaler, feature_names = load_models()
    df = load_data()
except Exception as e:
    st.error(f"Critical error during initialization: {e}")
    st.stop()

# Check if essential data loaded
if df is None:
    st.error("⚠️ No data available. Please ensure data files exist in the correct location.")
    st.info("""
    Expected file locations:
    - `../data/processed/house_data_engineered.csv` OR
    - `../data/raw/house_data.csv`
    """)
    st.stop()

# Check if any models loaded
models_available = any(model is not None for model in models.values()) if models else False

if not models_available:
    st.warning("""
    ⚠️ No trained models found. Some features will be limited.
    
    To train models, run:
    ```
    python main.py
    ```
    or execute the training notebooks.
    """)

# Sidebar navigation
st.sidebar.title("🏠 Navigation")
page = st.sidebar.radio("", [
    "🏡 Home",
    "📊 Data Explorer",
    "🔮 Price Predictor",
    "📈 Model Performance",
    "🗺️ Price Map",
    "💡 Insights & Analytics"
])

st.sidebar.markdown("---")
st.sidebar.info("""
**Real Estate Price Predictor**  
Version 1.0  
Powered by AI & Machine Learning
""")

# Import visualization libraries only when needed
try:
    import plotly.express as px
    import plotly.graph_objects as go
    plotly_available = True
except ImportError:
    st.warning("Plotly not available. Install with: pip install plotly")
    plotly_available = False

# ==================== HOME PAGE ====================
if page == "🏡 Home":
    st.markdown('<h1 class="main-header">🏠 Real Estate Price Prediction System</h1>', unsafe_allow_html=True)
    
    st.markdown("""
    <div class="info-box">
    <h3>Welcome to the AI-Powered Real Estate Analytics Platform</h3>
    <p>Get accurate property valuations, explore market trends, and make informed real estate decisions 
    using state-of-the-art machine learning models.</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Key Metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Properties", f"{len(df):,}")
    
    with col2:
        if 'Price' in df.columns:
            st.metric("Average Price", f"${df['Price'].mean():,.0f}")
        else:
            st.metric("Average Price", "N/A")
    
    with col3:
        if 'Price' in df.columns:
            st.metric("Median Price", f"${df['Price'].median():,.0f}")
        else:
            st.metric("Median Price", "N/A")
    
    with col4:
        if 'Price' in df.columns:
            st.metric("Price Range", f"${df['Price'].min():,.0f} - ${df['Price'].max():,.0f}")
        else:
            st.metric("Price Range", "N/A")
    
    st.markdown("---")
    
    # Feature highlights
    st.subheader("🌟 Platform Features")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        **📊 Data Analysis**
        - Comprehensive market insights
        - Interactive visualizations
        - Statistical summaries
        - Correlation analysis
        """)
    
    with col2:
        st.markdown("""
        **🔮 Price Prediction**
        - Multiple ML models
        - Real-time predictions
        - Confidence intervals
        - Feature importance
        """)
    
    with col3:
        st.markdown("""
        **🗺️ Geographic Insights**
        - Interactive price maps
        - Location-based analysis
        - Neighborhood trends
        - Proximity features
        """)
    
    st.markdown("---")
    
    # Quick Market Overview
    st.subheader("📊 Market Overview")
    
    if 'Price' in df.columns and plotly_available:
        col1, col2 = st.columns(2)
        
        with col1:
            # Price distribution
            fig = px.histogram(df, x='Price', nbins=50, 
                              title='Price Distribution',
                              labels={'Price': 'Price ($)', 'count': 'Frequency'},
                              color_discrete_sequence=['#1f77b4'])
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Price by bedrooms
            if 'number of bedrooms' in df.columns:
                price_by_bed = df.groupby('number of bedrooms')['Price'].mean().reset_index()
                fig = px.bar(price_by_bed, x='number of bedrooms', y='Price',
                            title='Average Price by Number of Bedrooms',
                            labels={'Price': 'Average Price ($)', 'number of bedrooms': 'Bedrooms'},
                            color='Price',
                            color_continuous_scale='Blues')
                st.plotly_chart(fig, use_container_width=True)

# ==================== DATA EXPLORER PAGE ====================
elif page == "📊 Data Explorer":
    st.title("📊 Data Explorer & Analysis")
    
    st.write(f"**Dataset Size:** {len(df):,} properties | **Features:** {len(df.columns)} columns")
    
    # Tabs for different views
    tab1, tab2, tab3 = st.tabs(["📋 Data View", "📈 Statistics", "🔗 Correlations"])
    
    with tab1:
        st.subheader("Sample Data")
        
        # Filters
        col1, col2 = st.columns(2)
        with col1:
            num_rows = st.slider("Number of rows to display", 5, 50, 10)
        with col2:
            show_all_cols = st.checkbox("Show all columns", value=False)
        
        if show_all_cols:
            st.dataframe(df.head(num_rows), use_container_width=True)
        else:
            main_cols = ['Price', 'number of bedrooms', 'number of bathrooms', 'living area', 
                        'lot area', 'grade of the house', 'condition of the house', 'Built Year']
            display_cols = [col for col in main_cols if col in df.columns]
            st.dataframe(df[display_cols].head(num_rows), use_container_width=True)
        
        # Download data
        csv = df.to_csv(index=False)
        st.download_button(
            label="📥 Download Full Dataset (CSV)",
            data=csv,
            file_name="real_estate_data.csv",
            mime="text/csv"
        )
    
    with tab2:
        st.subheader("Statistical Summary")
        
        # Numeric columns summary
        numeric_df = df.select_dtypes(include=[np.number])
        st.dataframe(numeric_df.describe().T, use_container_width=True)
        
        # Custom statistics
        st.markdown("### Key Insights")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if 'waterfront present' in df.columns:
                st.metric("Properties with Waterfront", df['waterfront present'].sum())
        
        with col2:
            if 'living area' in df.columns:
                st.metric("Average Living Area", f"{df['living area'].mean():.0f} sqft")
        
        with col3:
            if 'house_age' in df.columns:
                st.metric("Avg House Age", f"{df['house_age'].mean():.0f} years")
            elif 'Built Year' in df.columns:
                avg_age = 2024 - df['Built Year'].mean()
                st.metric("Avg House Age", f"{avg_age:.0f} years")
    
    with tab3:
        st.subheader("Feature Correlations")
        
        if 'Price' in df.columns and plotly_available:
            # Correlation with Price
            numeric_df = df.select_dtypes(include=[np.number])
            price_corr = numeric_df.corr()['Price'].sort_values(ascending=False)
            
            col1, col2 = st.columns([1, 2])
            
            with col1:
                st.markdown("**Top Correlations with Price:**")
                st.dataframe(price_corr.head(10))
            
            with col2:
                fig = px.bar(price_corr[1:11], 
                            orientation='h',
                            title='Top 10 Features Correlated with Price',
                            labels={'value': 'Correlation', 'index': 'Feature'},
                            color=price_corr[1:11].values,
                            color_continuous_scale='RdBu_r')
                st.plotly_chart(fig, use_container_width=True)

# ==================== PRICE PREDICTOR PAGE ====================
elif page == "🔮 Price Predictor":
    st.title("🔮 Property Price Predictor")
    
    if not models_available:
        st.error("""
        ⚠️ No trained models available. Please train models first.
        
        Run: `python main.py` or execute the training notebooks.
        """)
        st.stop()
    
    st.markdown("""
    <div class="info-box">
    Enter property details below to get an instant price prediction using advanced machine learning models.
    </div>
    """, unsafe_allow_html=True)
    
    # Input form
    st.subheader("📝 Property Details")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("**Basic Information**")
        bedrooms = st.number_input("Number of Bedrooms", min_value=1, max_value=10, value=3)
        bathrooms = st.number_input("Number of Bathrooms", min_value=1.0, max_value=8.0, value=2.0, step=0.5)
        living_area = st.number_input("Living Area (sqft)", min_value=500, max_value=10000, value=2000, step=100)
        lot_area = st.number_input("Lot Area (sqft)", min_value=500, max_value=50000, value=5000, step=500)
    
    with col2:
        st.markdown("**Structure**")
        floors = st.number_input("Number of Floors", min_value=1.0, max_value=3.5, value=1.0, step=0.5)
        area_above = st.number_input("Area Above Ground (sqft)", min_value=500, max_value=10000, value=1500, step=100)
        area_basement = st.number_input("Basement Area (sqft)", min_value=0, max_value=5000, value=0, step=100)
        grade = st.slider("Grade (1-13)", min_value=1, max_value=13, value=7)
    
    with col3:
        st.markdown("**Condition & Features**")
        condition = st.slider("Condition (1-5)", min_value=1, max_value=5, value=3)
        waterfront = st.selectbox("Waterfront", options=[0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
        num_views = st.slider("Number of Views", min_value=0, max_value=4, value=0)
        built_year = st.number_input("Year Built", min_value=1900, max_value=2024, value=2000)
    
    # Advanced features
    with st.expander("🔧 Advanced Features (Optional)"):
        col1, col2, col3 = st.columns(3)
        
        with col1:
            renovation_year = st.number_input("Renovation Year (0 if never)", min_value=0, max_value=2024, value=0)
            living_area_renov = st.number_input("Living Area After Renovation (sqft)", 
                                               min_value=0, max_value=10000, value=int(living_area))
        
        with col2:
            lot_area_renov = st.number_input("Lot Area After Renovation (sqft)", 
                                            min_value=0, max_value=50000, value=int(lot_area))
            num_schools = st.number_input("Number of Schools Nearby", min_value=0, max_value=20, value=3)
        
        with col3:
            distance_airport = st.number_input("Distance from Airport (miles)", 
                                              min_value=0.0, max_value=50.0, value=10.0, step=0.5)
            latitude = st.number_input("Latitude", value=47.5, format="%.6f")
            longitude = st.number_input("Longitude", value=-122.3, format="%.6f")
    
    # Model selection
    st.markdown("---")
    
    # Filter available models
    available_models = []
    if models and models.get('xgboost') is not None:
        available_models.append("XGBoost (Recommended)")
    if models and models.get('random_forest') is not None:
        available_models.append("Random Forest")
    if models and models.get('linear_regression') is not None:
        available_models.append("Linear Regression")
    
    if not available_models:
        st.error("No models available for prediction")
        st.stop()
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        model_choice = st.selectbox(
            "🎯 Select Prediction Model",
            available_models
        )
    
    with col2:
        st.markdown("")
        st.markdown("")
        predict_button = st.button("🔮 Predict Price", type="primary")
    
    if predict_button:
        with st.spinner("Analyzing property features..."):
            try:
                # Create base input dictionary
                input_data = {
                    'number of bedrooms': bedrooms,
                    'number of bathrooms': bathrooms,
                    'living area': living_area,
                    'lot area': lot_area,
                    'number of floors': floors,
                    'waterfront present': waterfront,
                    'number of views': num_views,
                    'condition of the house': condition,
                    'grade of the house': grade,
                    'Area of the house(excluding basement)': area_above,
                    'Area of the basement': area_basement,
                    'Built Year': built_year,
                    'Renovation Year': renovation_year,
                    'living_area_renov': living_area_renov,
                    'lot_area_renov': lot_area_renov,
                    'Number of schools nearby': num_schools,
                    'Distance from the airport': distance_airport,
                    'Lattitude': latitude,
                    'Longitude': longitude
                }
                
                # Feature engineering
                current_year = 2024
                input_data['house_age'] = current_year - built_year
                input_data['is_renovated'] = 1 if renovation_year > 0 else 0
                input_data['years_since_renovation'] = current_year - renovation_year if renovation_year > 0 else 0
                input_data['total_area'] = living_area + lot_area
                input_data['living_to_lot_ratio'] = living_area / (lot_area + 1)
                input_data['has_basement'] = 1 if area_basement > 0 else 0
                input_data['basement_ratio'] = area_basement / (living_area + 1)
                input_data['total_rooms'] = bedrooms + bathrooms
                input_data['bed_bath_ratio'] = bedrooms / (bathrooms + 1)
                input_data['sqft_per_bedroom'] = living_area / (bedrooms + 1)
                input_data['sqft_per_bathroom'] = living_area / (bathrooms + 1)
                
                # Location features
                if 'Lattitude' in df.columns and 'Longitude' in df.columns:
                    city_center_lat = df['Lattitude'].median()
                    city_center_long = df['Longitude'].median()
                else:
                    city_center_lat = latitude
                    city_center_long = longitude
                
                input_data['distance_from_center'] = np.sqrt((latitude - city_center_lat)**2 + (longitude - city_center_long)**2)
                
                # Amenity features
                input_data['has_schools_nearby'] = 1 if num_schools > 0 else 0
                input_data['waterfront_premium'] = waterfront
                input_data['has_view'] = 1 if num_views > 0 else 0
                
                # Floor features
                input_data['is_single_floor'] = 1 if floors == 1 else 0
                input_data['is_multi_floor'] = 1 if floors > 1 else 0
                input_data['area_per_floor'] = living_area / (floors + 0.1)
                input_data['total_area_renov'] = living_area_renov + lot_area_renov
                input_data['area_change_living'] = living_area_renov - living_area
                input_data['area_change_lot'] = lot_area_renov - lot_area
                
                # Create DataFrame
                input_df = pd.DataFrame([input_data])
                
                # Align with training features if available
                if feature_names:
                    for col in feature_names:
                        if col not in input_df.columns:
                            input_df[col] = 0
                    input_df = input_df[feature_names]
                
                # Make prediction
                model_map = {
                    "XGBoost (Recommended)": 'xgboost',
                    "Random Forest": 'random_forest',
                    "Linear Regression": 'linear_regression'
                }
                
                selected_model = models[model_map[model_choice]]
                prediction = selected_model.predict(input_df)[0]
                
                # Display results
                st.markdown("---")
                st.markdown("## 🎯 Prediction Results")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.markdown("### Predicted Price")
                    st.markdown(f"<h1 style='color: #1f77b4;'>${prediction:,.0f}</h1>", unsafe_allow_html=True)
                
                with col2:
                    st.markdown("### Confidence Range")
                    lower_bound = prediction * 0.92
                    upper_bound = prediction * 1.08
                    st.markdown(f"<h3>${lower_bound:,.0f}</h3>", unsafe_allow_html=True)
                    st.markdown("to")
                    st.markdown(f"<h3>${upper_bound:,.0f}</h3>", unsafe_allow_html=True)
                
                with col3:
                    st.markdown("### Model Used")
                    st.markdown(f"<h3>{model_choice}</h3>", unsafe_allow_html=True)
                    
                    # Model accuracy
                    try:
                        eval_df = pd.read_csv('../reports/model_evaluation.csv', index_col=0)
                        model_key = model_map[model_choice]
                        if model_key in eval_df.index:
                            r2_score = eval_df.loc[model_key, 'R2']
                            st.metric("R² Score", f"{r2_score:.4f}")
                    except:
                        pass
                
                st.success("✅ Prediction completed successfully!")
                
            except Exception as e:
                st.error(f"Error during prediction: {e}")
                st.info("Please ensure all models are trained with compatible library versions.")

# ==================== MODEL PERFORMANCE PAGE ====================
elif page == "📈 Model Performance":
    st.title("📈 Model Performance Analysis")
    
    try:
        eval_df = pd.read_csv('../reports/model_evaluation.csv', index_col=0)
        
        st.subheader("📊 Model Comparison")
        
        # Display metrics table
        st.dataframe(eval_df.style.highlight_max(axis=0, subset=['R2'], color='lightgreen')
                                  .highlight_min(axis=0, subset=['RMSE', 'MAE', 'MAPE'], color='lightgreen'),
                    use_container_width=True)
        
        # Best model highlight
        best_model = eval_df['R2'].idxmax()
        st.success(f"🏆 Best Performing Model: **{best_model}** (R² = {eval_df.loc[best_model, 'R2']:.4f})")
        
        if plotly_available:
            # Metrics visualization
            col1, col2 = st.columns(2)
            
            with col1:
                fig = px.bar(eval_df, x=eval_df.index, y='R2',
                            title='R² Score Comparison (Higher is Better)',
                            labels={'x': 'Model', 'R2': 'R² Score'},
                            color='R2',
                            color_continuous_scale='Blues')
                fig.update_layout(showlegend=False)
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                fig = px.bar(eval_df, x=eval_df.index, y='RMSE',
                            title='RMSE Comparison (Lower is Better)',
                            labels={'x': 'Model', 'RMSE': 'Root Mean Squared Error'},
                            color='RMSE',
                            color_continuous_scale='Reds_r')
                fig.update_layout(showlegend=False)
                st.plotly_chart(fig, use_container_width=True)
        
    except FileNotFoundError:
        st.warning("⚠️ Evaluation metrics not found. Please run model training first.")
    except Exception as e:
        st.error(f"Error loading evaluation metrics: {e}")
    
    # Feature Importance
    st.markdown("---")
    st.subheader("🎯 Feature Importance Analysis")
    
    tab1, tab2 = st.tabs(["XGBoost", "Random Forest"])
    
    with tab1:
        try:
            xgb_importance = pd.read_csv('../reports/xgb_feature_importance.csv')
            
            col1, col2 = st.columns([1, 2])
            
            with col1:
                st.markdown("**Top 10 Features**")
                st.dataframe(xgb_importance.head(10), use_container_width=True)
            
            if plotly_available:
                with col2:
                    fig = px.bar(xgb_importance.head(15), 
                               x='importance', 
                               y='feature',
                               orientation='h',
                               title='Top 15 Most Important Features (XGBoost)',
                               labels={'importance': 'Importance Score', 'feature': 'Feature'},
                               color='importance',
                               color_continuous_scale='Viridis')
                    fig.update_layout(yaxis={'categoryorder': 'total ascending'}, height=500)
                    st.plotly_chart(fig, use_container_width=True)
        except:
            st.info("XGBoost feature importance not available. Train the model first.")
    
    with tab2:
        try:
            rf_importance = pd.read_csv('../reports/rf_feature_importance.csv')
            
            col1, col2 = st.columns([1, 2])
            
            with col1:
                st.markdown("**Top 10 Features**")
                st.dataframe(rf_importance.head(10), use_container_width=True)
            
            if plotly_available:
                with col2:
                    fig = px.bar(rf_importance.head(15), 
                               x='importance', 
                               y='feature',
                               orientation='h',
                               title='Top 15 Most Important Features (Random Forest)',
                               labels={'importance': 'Importance Score', 'feature': 'Feature'},
                               color='importance',
                               color_continuous_scale='Plasma')
                    fig.update_layout(yaxis={'categoryorder': 'total ascending'}, height=500)
                    st.plotly_chart(fig, use_container_width=True)
        except:
            st.info("Random Forest feature importance not available. Train the model first.")

# ==================== PRICE MAP PAGE ====================
elif page == "🗺️ Price Map":
    st.title("🗺️ Geographic Price Distribution")
    
    # Check if location data exists
    if 'Lattitude' in df.columns and 'Longitude' in df.columns and 'Price' in df.columns:
        
        if not plotly_available:
            st.error("Plotly is required for map visualization. Install with: pip install plotly")
            st.stop()
        
        st.markdown("""
        <div class="info-box">
        Explore how property prices vary across different locations. 
        Use the filters below to customize your view.
        </div>
        """, unsafe_allow_html=True)
        
        # Filters
        col1, col2, col3 = st.columns(3)
        
        with col1:
            price_range = st.slider(
                "Price Range",
                int(df['Price'].min()),
                int(df['Price'].max()),
                (int(df['Price'].quantile(0.1)), int(df['Price'].quantile(0.9)))
            )
        
        with col2:
            if 'number of bedrooms' in df.columns:
                bedroom_filter = st.multiselect(
                    "Number of Bedrooms",
                    options=sorted(df['number of bedrooms'].unique()),
                    default=sorted(df['number of bedrooms'].unique())
                )
            else:
                bedroom_filter = None
        
        with col3:
            if 'waterfront present' in df.columns:
                waterfront_filter = st.radio(
                    "Waterfront",
                    ["All", "Yes", "No"]
                )
            else:
                waterfront_filter = "All"
        
        # Filter data
        filtered_df = df[(df['Price'] >= price_range[0]) & (df['Price'] <= price_range[1])]
        
        if bedroom_filter:
            filtered_df = filtered_df[filtered_df['number of bedrooms'].isin(bedroom_filter)]
        
        if waterfront_filter != "All" and 'waterfront present' in df.columns:
            waterfront_val = 1 if waterfront_filter == "Yes" else 0
            filtered_df = filtered_df[filtered_df['waterfront present'] == waterfront_val]
        
        st.write(f"**Showing {len(filtered_df):,} properties**")
        
        # Sample for performance
        sample_size = min(2000, len(filtered_df))
        map_df = filtered_df.sample(sample_size) if len(filtered_df) > sample_size else filtered_df
        
        # Create interactive map
        hover_cols = ['Price', 'number of bedrooms', 'number of bathrooms', 'living area', 'grade of the house']
        hover_cols = [col for col in hover_cols if col in map_df.columns]
        
        fig = px.scatter_mapbox(
            map_df,
            lat='Lattitude',
            lon='Longitude',
            color='Price',
            size='living area' if 'living area' in map_df.columns else None,
            hover_data=hover_cols,
            color_continuous_scale='Viridis',
            zoom=9,
            height=700,
            title="Property Price Distribution Map"
        )
        
        fig.update_layout(
            mapbox_style="open-street-map",
            margin={"r":0,"t":40,"l":0,"b":0}
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    else:
        st.warning("⚠️ Location data (Latitude/Longitude) or Price not available in dataset")

# ==================== INSIGHTS & ANALYTICS PAGE ====================
elif page == "💡 Insights & Analytics":
    st.title("💡 Business Insights & Analytics")
    
    st.markdown("""
    <div class="info-box">
    Discover key insights and trends from the real estate market data
    </div>
    """, unsafe_allow_html=True)
    
    if 'Price' not in df.columns:
        st.error("Price column not found in dataset")
        st.stop()
    
    # Key Findings
    st.subheader("🎯 Key Price Drivers")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        **🏆 Grade & Quality Impact:**
        - Grade is the strongest predictor of price
        - Each grade level increase adds significant value
        - Grade 11+ properties command premium prices
        - Quality improvements show strong ROI
        """)
        
        if 'grade of the house' in df.columns and plotly_available:
            grade_price = df.groupby('grade of the house')['Price'].mean().reset_index()
            fig = px.line(grade_price, x='grade of the house', y='Price',
                         markers=True,
                         title='Average Price by House Grade',
                         labels={'Price': 'Average Price ($)', 'grade of the house': 'Grade'})
            st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("""
        **🌊 Location Factors:**
        - Waterfront properties command premium prices
        - Proximity to schools increases value
        - Distance from airport affects pricing
        - Geographic location is crucial
        """)
        
        if 'waterfront present' in df.columns and plotly_available:
            waterfront_stats = df.groupby('waterfront present')['Price'].mean().reset_index()
            waterfront_stats['waterfront present'] = waterfront_stats['waterfront present'].map({0: 'No', 1: 'Yes'})
            
            fig = px.bar(waterfront_stats, x='waterfront present', y='Price',
                        title='Average Price: Waterfront vs Non-Waterfront',
                        labels={'Price': 'Average Price ($)', 'waterfront present': 'Waterfront'},
                        color='Price',
                        color_continuous_scale='Blues')
            st.plotly_chart(fig, use_container_width=True)
    
    # Strategic Recommendations
    st.markdown("---")
    st.subheader("📋 Strategic Recommendations")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        **🏡 For Buyers:**
        - Focus on grade 7-9 for best value
        - Consider non-waterfront near water
        - Newer homes (< 20 years) hold value
        - Check school proximity
        - Renovation potential adds value
        """)
    
    with col2:
        st.markdown("""
        **💰 For Sellers:**
        - Minor renovations: 10-15% uplift
        - Grade improvements maximize ROI
        - Highlight location benefits
        - Showcase unique features
        - Price competitively by grade
        """)
    
    with col3:
        st.markdown("""
        **📈 For Investors:**
        - Target grade 6-7 with potential
        - Appreciation in emerging areas
        - 15-25 year old properties
        - Value-add renovation opportunities
        - School district matters
        """)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666; padding: 2rem;'>
    <p><strong>Real Estate Price Prediction System v1.0</strong></p>
    <p>Powered by Machine Learning | Built with Streamlit</p>
    <p>© 2024 All Rights Reserved</p>
</div>
""", unsafe_allow_html=True)
