import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

from quantum_fraud_detector import QuantumFraudDetector
from data_generator import FinancialDataGenerator

# Page configuration
st.set_page_config(
    page_title="Quantum Fraud Detection System",
    page_icon="🔐",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #ff7f0e;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    .metric-card {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .quantum-info {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

def main():
    # Header
    st.markdown('<h1 class="main-header">🔐 Quantum Fraud Detection System</h1>', unsafe_allow_html=True)
    
    st.markdown("""
    <div class="quantum-info">
        <h3>🌌 Quantum Machine Learning for Financial Security</h3>
        <p>This application demonstrates quantum-inspired fraud detection for financial transactions. 
        When quantum libraries are available, it uses Qiskit and quantum machine learning algorithms to encode 
        classical features into quantum states. Currently using a high-performance classical machine learning 
        fallback with Random Forest to identify suspicious transaction patterns.</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Initialize session state
    if 'data_generated' not in st.session_state:
        st.session_state.data_generated = False
    if 'model_trained' not in st.session_state:
        st.session_state.model_trained = False
    if 'quantum_detector' not in st.session_state:
        st.session_state.quantum_detector = None
    if 'dataset' not in st.session_state:
        st.session_state.dataset = None
    if 'test_data' not in st.session_state:
        st.session_state.test_data = None
    if 'test_labels' not in st.session_state:
        st.session_state.test_labels = None
    
    # Sidebar
    st.sidebar.title("🎛️ Control Panel")
    st.sidebar.markdown("---")
    
    # Dataset Generation Section
    st.sidebar.markdown("### 📊 Dataset Configuration")
    n_samples = st.sidebar.slider("Number of samples", 100, 2000, 1000, step=100)
    fraud_rate = st.sidebar.slider("Fraud rate (%)", 5, 30, 15)
    n_qubits = st.sidebar.selectbox("Number of qubits", [2, 3, 4], index=1)
    
    if st.sidebar.button("🚀 Generate Dataset", type="primary"):
        with st.spinner("Generating synthetic financial transaction data..."):
            data_gen = FinancialDataGenerator(n_samples=n_samples, fraud_rate=fraud_rate/100)
            X, y = data_gen.generate_data()
            st.session_state.dataset = pd.DataFrame(X, columns=data_gen.feature_names)
            st.session_state.dataset['is_fraud'] = y
            st.session_state.data_generated = True
            st.success(f"✅ Generated {n_samples} transaction records!")
    
    # Model Training Section
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🧠 Quantum Model Training")
    
    if st.session_state.data_generated:
        if st.sidebar.button("⚡ Train Quantum Classifier", type="primary"):
            with st.spinner("Training quantum fraud detection model..."):
                # Initialize quantum detector
                detector = QuantumFraudDetector(n_qubits=n_qubits)
                
                # Prepare data
                X = st.session_state.dataset.drop('is_fraud', axis=1).values
                y = st.session_state.dataset['is_fraud'].values
                
                # Train model
                detector.fit(X, y)
                
                # Get test data for evaluation
                st.session_state.test_data, st.session_state.test_labels = detector.get_test_data()
                st.session_state.quantum_detector = detector
                st.session_state.model_trained = True
                
                st.success("✅ Quantum model trained successfully!")
    
    # Main content
    if st.session_state.data_generated:
        display_dataset_overview()
        
        if st.session_state.model_trained:
            display_model_performance()
            display_quantum_prediction_interface()
    else:
        st.info("👆 Please generate a dataset using the sidebar controls to get started!")

def display_dataset_overview():
    st.markdown('<h2 class="sub-header">📊 Dataset Overview</h2>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("Transaction Data Preview")
        st.dataframe(st.session_state.dataset.head(10), use_container_width=True)
        
        # Dataset statistics
        st.subheader("Dataset Statistics")
        stats_df = st.session_state.dataset.describe()
        st.dataframe(stats_df, use_container_width=True)
    
    with col2:
        # Fraud distribution
        fraud_counts = st.session_state.dataset['is_fraud'].value_counts()
        
        fig = px.pie(
            values=fraud_counts.values,
            names=['Legitimate', 'Fraudulent'],
            title="Transaction Distribution",
            color_discrete_sequence=['#2E8B57', '#DC143C']
        )
        fig.update_traces(textinfo='percent+label+value')
        st.plotly_chart(fig, use_container_width=True)
        
        # Feature correlations
        st.subheader("Feature Correlations")
        corr_matrix = st.session_state.dataset.select_dtypes(include=[np.number]).corr()
        fig = px.imshow(
            corr_matrix,
            title="Correlation Heatmap",
            color_continuous_scale='RdBu_r'
        )
        st.plotly_chart(fig, use_container_width=True)

def display_model_performance():
    st.markdown('<h2 class="sub-header">🎯 Quantum Model Performance</h2>', unsafe_allow_html=True)
    
    detector = st.session_state.quantum_detector
    metrics = detector.get_metrics()
    
    # Performance metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Accuracy", f"{metrics['accuracy']:.3f}", f"{(metrics['accuracy']-0.5)*100:.1f}%")
    with col2:
        st.metric("Precision", f"{metrics['precision']:.3f}", f"{(metrics['precision']-0.5)*100:.1f}%")
    with col3:
        st.metric("Recall", f"{metrics['recall']:.3f}", f"{(metrics['recall']-0.5)*100:.1f}%")
    with col4:
        st.metric("F1 Score", f"{metrics['f1']:.3f}", f"{(metrics['f1']-0.5)*100:.1f}%")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        # Confusion Matrix
        st.subheader("Confusion Matrix")
        cm = metrics['confusion_matrix']
        
        fig = px.imshow(
            cm,
            text_auto=True,
            aspect="auto",
            title="Confusion Matrix",
            labels=dict(x="Predicted", y="Actual"),
            x=['Legitimate', 'Fraudulent'],
            y=['Legitimate', 'Fraudulent'],
            color_continuous_scale='Blues'
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # ROC Curve (if available)
        st.subheader("Model Architecture")
        st.info(f"""
        **Quantum Circuit Details:**
        - Number of qubits: {detector.n_qubits}
        - Feature map: ZZFeatureMap
        - Ansatz: RealAmplitudes
        - Backend: Aer Simulator
        - Optimizer: COBYLA
        - Training samples: {len(detector.X_train)}
        - Test samples: {len(st.session_state.test_data)}
        """)
        
        # Feature importance (PCA components)
        if hasattr(detector, 'pca') and detector.pca is not None:
            st.subheader("PCA Component Importance")
            components_df = pd.DataFrame(
                detector.pca.components_.T,
                columns=[f'PC{i+1}' for i in range(detector.n_qubits)],
                index=detector.feature_names
            )
            fig = px.bar(
                components_df.abs().sum(axis=1).sort_values(ascending=True),
                orientation='h',
                title="Feature Importance (PCA)"
            )
            st.plotly_chart(fig, use_container_width=True)

def display_quantum_prediction_interface():
    st.markdown('<h2 class="sub-header">🔮 Real-time Fraud Prediction</h2>', unsafe_allow_html=True)
    
    st.markdown("""
    Enter transaction details below to get a real-time fraud prediction from our quantum classifier:
    """)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Input form for custom prediction
        with st.form("prediction_form"):
            st.subheader("Transaction Details")
            
            col_a, col_b = st.columns(2)
            
            with col_a:
                amount = st.number_input("Transaction Amount ($)", min_value=0.01, max_value=50000.0, value=100.0, step=1.0)
                hour = st.slider("Transaction Hour (0-23)", 0, 23, 14)
                user_age = st.slider("User Age", 18, 80, 35)
            
            with col_b:
                merchant_risk = st.slider("Merchant Risk Score", 0.0, 1.0, 0.3, step=0.01)
                freq_24h = st.number_input("Transaction Frequency (24h)", min_value=0, max_value=50, value=3)
            
            predict_button = st.form_submit_button("🔍 Predict Fraud Risk", type="primary")
        
        if predict_button:
            # Make prediction
            input_data = np.array([[amount, hour, merchant_risk, user_age, freq_24h]])
            
            with st.spinner("Quantum prediction in progress..."):
                prediction = st.session_state.quantum_detector.predict(input_data)[0]
                prediction_proba = st.session_state.quantum_detector.predict_proba(input_data)[0]
            
            # Display prediction result
            if prediction == 1:
                st.error(f"🚨 **FRAUD DETECTED** - Risk Score: {prediction_proba[1]:.2%}")
            else:
                st.success(f"✅ **LEGITIMATE TRANSACTION** - Confidence: {prediction_proba[0]:.2%}")
    
    with col2:
        st.subheader("Sample Predictions")
        if st.button("🎲 Generate Random Test Cases"):
            # Generate a few random test cases
            test_cases = []
            for i in range(5):
                idx = np.random.randint(0, len(st.session_state.test_data))
                sample = st.session_state.test_data[idx]
                actual = st.session_state.test_labels[idx]
                pred = st.session_state.quantum_detector.predict(sample.reshape(1, -1))[0]
                
                test_cases.append({
                    'Amount': f"${sample[0]:.2f}",
                    'Hour': int(sample[1]),
                    'Risk Score': f"{sample[2]:.2f}",
                    'Actual': 'Fraud' if actual == 1 else 'Legit',
                    'Predicted': 'Fraud' if pred == 1 else 'Legit',
                    'Correct': '✅' if actual == pred else '❌'
                })
            
            test_df = pd.DataFrame(test_cases)
            st.dataframe(test_df, use_container_width=True)

if __name__ == "__main__":
    main()
