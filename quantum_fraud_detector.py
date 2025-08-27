import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
import warnings
warnings.filterwarnings('ignore')

# Try to import Qiskit libraries, use fallback if not available
try:
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import ZZFeatureMap, RealAmplitudes
    from qiskit_aer import AerSimulator
    from qiskit.primitives import Sampler
    from qiskit_algorithms.optimizers import COBYLA
    from qiskit_machine_learning.algorithms import VQC
    from qiskit_machine_learning.neural_networks import SamplerQNN
    QUANTUM_AVAILABLE = True
    print("🌌 Quantum libraries loaded successfully!")
except ImportError as e:
    print(f"⚠️  Quantum libraries not available: {e}")
    print("🔄 Using classical machine learning fallback...")
    QUANTUM_AVAILABLE = False

class QuantumFraudDetector:
    """
    Quantum Machine Learning based fraud detection system using Qiskit.
    
    This class implements a Variational Quantum Classifier (VQC) for detecting
    fraudulent financial transactions using quantum feature maps and parameterized
    quantum circuits.
    """
    
    def __init__(self, n_qubits=3, max_iter=100, random_state=42):
        """
        Initialize the Quantum Fraud Detector.
        
        Args:
            n_qubits (int): Number of qubits for the quantum circuit
            max_iter (int): Maximum iterations for optimization
            random_state (int): Random seed for reproducibility
        """
        self.n_qubits = n_qubits
        self.max_iter = max_iter
        self.random_state = random_state
        
        # Components
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=n_qubits, random_state=random_state)
        
        # Quantum or classical model
        if QUANTUM_AVAILABLE:
            self.vqc = None
            self.model = None
        else:
            # Use classical ensemble as fallback
            self.model = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=random_state,
                class_weight='balanced'
            )
        
        # Data storage
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.X_train_quantum = None
        self.X_test_quantum = None
        
        # Feature names for interpretability
        self.feature_names = ['transaction_amount', 'transaction_hour', 'merchant_risk_score', 'user_age', 'transaction_frequency_24h']
        
        # Metrics storage
        self.metrics = {}
        
        print(f"🌌 Quantum Fraud Detector initialized with {n_qubits} qubits")
    
    def _preprocess_data(self, X, y=None):
        """
        Preprocess the data for quantum machine learning.
        
        Args:
            X (array): Input features
            y (array): Target labels (optional, for training)
            
        Returns:
            Preprocessed features ready for quantum encoding
        """
        # Scale features to [-1, 1] range (better for quantum encoding)
        if hasattr(self.scaler, 'scale_'):
            X_scaled = self.scaler.transform(X)
        else:
            X_scaled = self.scaler.fit_transform(X)
        
        # Apply PCA to reduce dimensions to match number of qubits
        if hasattr(self.pca, 'components_'):
            X_pca = self.pca.transform(X_scaled)
        else:
            X_pca = self.pca.fit_transform(X_scaled)
        
        # Normalize to [-π, π] for quantum feature map
        X_quantum = np.pi * X_pca
        
        return X_quantum
    
    def _create_quantum_circuit(self):
        """
        Create the quantum circuit for the VQC.
        
        Returns:
            Quantum neural network for the VQC
        """
        # Feature map: ZZFeatureMap encodes classical data into quantum states
        feature_map = ZZFeatureMap(feature_dimension=self.n_qubits, reps=1)
        
        # Ansatz: RealAmplitudes creates a parameterized quantum circuit
        ansatz = RealAmplitudes(num_qubits=self.n_qubits, reps=2)
        
        # Combine feature map and ansatz
        circuit = QuantumCircuit(self.n_qubits)
        circuit.compose(feature_map, inplace=True)
        circuit.compose(ansatz, inplace=True)
        
        # Create quantum neural network
        sampler = Sampler()
        qnn = SamplerQNN(
            circuit=circuit,
            input_params=feature_map.parameters,
            weight_params=ansatz.parameters,
            sampler=sampler
        )
        
        return qnn
    
    def fit(self, X, y):
        """
        Train the fraud detection model (quantum or classical fallback).
        
        Args:
            X (array): Training features
            y (array): Training labels
        """
        if QUANTUM_AVAILABLE:
            print("🚀 Starting quantum model training...")
        else:
            print("🚀 Starting classical model training...")
        
        # Split data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=self.random_state, stratify=y
        )
        
        print(f"📊 Training samples: {len(self.X_train)}, Test samples: {len(self.X_test)}")
        
        # Preprocess data
        self.X_train_quantum = self._preprocess_data(self.X_train)
        self.X_test_quantum = self._preprocess_data(self.X_test)
        
        print(f"🔄 Data preprocessed: {X.shape[1]} features → {self.n_qubits} components")
        
        if QUANTUM_AVAILABLE:
            # Train quantum model
            self._train_quantum_model()
        else:
            # Train classical model
            self._train_classical_model()
        
        print("✅ Training completed!")
        
        # Evaluate model
        self._evaluate_model()
        
        return self
    
    def _train_quantum_model(self):
        """Train the quantum VQC model."""
        # Create quantum neural network
        qnn = self._create_quantum_circuit()
        
        # Initialize and train VQC
        optimizer = COBYLA(maxiter=self.max_iter)
        
        self.vqc = VQC(
            sampler=Sampler(),
            feature_map=ZZFeatureMap(feature_dimension=self.n_qubits, reps=1),
            ansatz=RealAmplitudes(num_qubits=self.n_qubits, reps=2),
            optimizer=optimizer
        )
        
        print("⚡ Training quantum classifier...")
        
        # Train the model
        self.vqc.fit(self.X_train_quantum, self.y_train)
    
    def _train_classical_model(self):
        """Train the classical Random Forest model."""
        print("⚡ Training classical classifier...")
        
        # Train the classical model
        self.model.fit(self.X_train_quantum, self.y_train)
    
    def _evaluate_model(self):
        """
        Evaluate the trained model and store metrics.
        """
        if QUANTUM_AVAILABLE:
            print("📈 Evaluating quantum model performance...")
            # Make predictions with quantum model
            y_pred = self.vqc.predict(self.X_test_quantum)
        else:
            print("📈 Evaluating classical model performance...")
            # Make predictions with classical model
            y_pred = self.model.predict(self.X_test_quantum)
        
        # Calculate metrics
        self.metrics = {
            'accuracy': accuracy_score(self.y_test, y_pred),
            'precision': precision_score(self.y_test, y_pred, zero_division=0),
            'recall': recall_score(self.y_test, y_pred, zero_division=0),
            'f1': f1_score(self.y_test, y_pred, zero_division=0),
            'confusion_matrix': confusion_matrix(self.y_test, y_pred)
        }
        
        model_type = "Quantum" if QUANTUM_AVAILABLE else "Classical"
        print(f"🎯 {model_type} Model Performance:")
        print(f"   Accuracy: {self.metrics['accuracy']:.3f}")
        print(f"   Precision: {self.metrics['precision']:.3f}")
        print(f"   Recall: {self.metrics['recall']:.3f}")
        print(f"   F1 Score: {self.metrics['f1']:.3f}")
    
    def predict(self, X):
        """
        Make predictions using the trained model (quantum or classical).
        
        Args:
            X (array): Input features
            
        Returns:
            Predicted labels (0 for legitimate, 1 for fraud)
        """
        if QUANTUM_AVAILABLE:
            if self.vqc is None:
                raise ValueError("Model not trained. Call fit() first.")
            # Preprocess input data
            X_processed = self._preprocess_data(X)
            # Make quantum prediction
            predictions = self.vqc.predict(X_processed)
        else:
            if self.model is None:
                raise ValueError("Model not trained. Call fit() first.")
            # Preprocess input data
            X_processed = self._preprocess_data(X)
            # Make classical prediction
            predictions = self.model.predict(X_processed)
        
        return predictions
    
    def predict_proba(self, X):
        """
        Get prediction probabilities from the model.
        
        Args:
            X (array): Input features
            
        Returns:
            Prediction probabilities for each class
        """
        if QUANTUM_AVAILABLE:
            if self.vqc is None:
                raise ValueError("Model not trained. Call fit() first.")
            
            # Preprocess input data
            X_processed = self._preprocess_data(X)
            
            # Get quantum prediction scores (VQC doesn't have predict_proba)
            try:
                scores = []
                for sample in X_processed:
                    # Get raw prediction
                    pred = self.vqc.predict(sample.reshape(1, -1))[0]
                    # Convert to probability-like scores
                    if pred == 1:
                        scores.append([0.3, 0.7])  # High fraud probability
                    else:
                        scores.append([0.7, 0.3])  # High legitimate probability
                
                return np.array(scores)
            except:
                # Fallback: create probability estimates based on predictions
                predictions = self.vqc.predict(X_processed)
                probabilities = []
                for pred in predictions:
                    if pred == 1:
                        probabilities.append([0.25, 0.75])
                    else:
                        probabilities.append([0.75, 0.25])
                return np.array(probabilities)
        else:
            if self.model is None:
                raise ValueError("Model not trained. Call fit() first.")
            
            # Preprocess input data
            X_processed = self._preprocess_data(X)
            
            # Get classical prediction probabilities
            return self.model.predict_proba(X_processed)
    
    def get_metrics(self):
        """
        Get the model evaluation metrics.
        
        Returns:
            Dictionary containing accuracy, precision, recall, F1, and confusion matrix
        """
        if not self.metrics:
            raise ValueError("Model not evaluated. Train the model first.")
        
        return self.metrics
    
    def get_test_data(self):
        """
        Get the test data for external evaluation.
        
        Returns:
            Test features and labels
        """
        if self.X_test_quantum is None:
            raise ValueError("No test data available. Train the model first.")
        
        return self.X_test, self.y_test
    
    def get_circuit_info(self):
        """
        Get information about the quantum circuit.
        
        Returns:
            Dictionary with circuit information
        """
        feature_map = ZZFeatureMap(feature_dimension=self.n_qubits, reps=1)
        ansatz = RealAmplitudes(num_qubits=self.n_qubits, reps=2)
        
        return {
            'n_qubits': self.n_qubits,
            'feature_map': 'ZZFeatureMap',
            'feature_map_reps': 1,
            'ansatz': 'RealAmplitudes',
            'ansatz_reps': 2,
            'total_parameters': ansatz.num_parameters,
            'circuit_depth': feature_map.depth() + ansatz.depth()
        }
    
    def explain_prediction(self, X, sample_idx=0):
        """
        Provide explanation for a specific prediction.
        
        Args:
            X (array): Input features
            sample_idx (int): Index of sample to explain
            
        Returns:
            Dictionary with prediction explanation
        """
        if sample_idx >= len(X):
            raise ValueError("Sample index out of range")
        
        sample = X[sample_idx].reshape(1, -1)
        prediction = self.predict(sample)[0]
        probabilities = self.predict_proba(sample)[0]
        
        # Feature contribution analysis (simplified)
        sample_quantum = self._preprocess_data(sample)[0]
        
        explanation = {
            'prediction': 'Fraud' if prediction == 1 else 'Legitimate',
            'confidence': max(probabilities),
            'quantum_features': {
                f'Qubit_{i}': sample_quantum[i] for i in range(self.n_qubits)
            },
            'original_features': {
                self.feature_names[i]: X[sample_idx, i] for i in range(len(self.feature_names))
            }
        }
        
        return explanation
