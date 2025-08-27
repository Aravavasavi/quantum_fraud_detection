# Quantum Fraud Detection System

## Overview

A quantum machine learning application that uses Variational Quantum Classifiers (VQC) to detect fraudulent financial transactions. The system combines quantum computing algorithms with traditional machine learning preprocessing to classify transactions as legitimate or fraudulent. Built with Streamlit for the web interface, it provides an interactive dashboard for exploring quantum fraud detection capabilities with synthetic financial data.

## User Preferences

Preferred communication style: Simple, everyday language.

## System Architecture

### Frontend Architecture
- **Streamlit Web Application**: Single-page dashboard application with interactive visualizations
- **Component Structure**: Modular design with custom CSS styling for quantum-themed UI
- **Visualization Libraries**: 
  - Plotly for interactive charts and quantum circuit visualizations
  - Matplotlib/Seaborn for statistical plots
  - Real-time metric displays and performance dashboards

### Backend Architecture
- **Quantum ML Pipeline**: Three-stage processing architecture
  1. **Data Preprocessing**: StandardScaler normalization and PCA dimensionality reduction
  2. **Quantum Feature Mapping**: ZZFeatureMap for encoding classical data into quantum states
  3. **Variational Classification**: RealAmplitudes ansatz with COBYLA optimizer
- **Modular Design**: Separate classes for data generation, quantum detection, and web interface
- **State Management**: Streamlit session state for preserving quantum model training results

### Data Architecture
- **Synthetic Data Generation**: Configurable financial transaction simulator
- **Feature Engineering**: Five-dimensional feature space including transaction amounts, timing patterns, merchant risk scores, user demographics, and frequency analysis
- **Data Flow**: Raw generation → Normalization → PCA reduction → Quantum encoding → Classification

### Quantum Computing Framework
- **Qiskit Integration**: Full quantum development stack using IBM's Qiskit
- **Simulator Backend**: AerSimulator for local quantum circuit execution
- **Quantum Neural Network**: SamplerQNN architecture with parameterized quantum circuits
- **Optimization Strategy**: Classical-quantum hybrid approach using COBYLA optimizer

## External Dependencies

### Quantum Computing Stack
- **Qiskit**: Core quantum computing framework and algorithms
- **Qiskit Aer**: High-performance quantum circuit simulators
- **Qiskit Machine Learning**: Quantum machine learning algorithms and neural networks
- **Qiskit Algorithms**: Optimization algorithms for variational quantum circuits

### Data Science Libraries
- **Pandas**: Data manipulation and analysis framework
- **NumPy**: Numerical computing and array operations
- **Scikit-learn**: Classical machine learning preprocessing and metrics
- **Matplotlib/Seaborn**: Statistical visualization and plotting

### Web Framework
- **Streamlit**: Interactive web application framework for data science
- **Plotly**: Interactive visualization library for quantum circuit diagrams and performance metrics

### Development Tools
- **Python 3.x**: Core runtime environment
- **Warnings Module**: Error handling and logging suppression for cleaner output