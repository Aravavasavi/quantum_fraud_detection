import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class FinancialDataGenerator:
    """
    Generator for synthetic financial transaction data for fraud detection.
    
    This class creates realistic financial transaction data with features
    commonly used in fraud detection systems, including transaction patterns
    that distinguish between legitimate and fraudulent activities.
    """
    
    def __init__(self, n_samples=1000, fraud_rate=0.15, random_state=42):
        """
        Initialize the financial data generator.
        
        Args:
            n_samples (int): Total number of transaction samples to generate
            fraud_rate (float): Proportion of fraudulent transactions (0.0 to 1.0)
            random_state (int): Random seed for reproducibility
        """
        self.n_samples = n_samples
        self.fraud_rate = fraud_rate
        self.random_state = random_state
        self.feature_names = [
            'transaction_amount',
            'transaction_hour', 
            'merchant_risk_score',
            'user_age',
            'transaction_frequency_24h'
        ]
        
        # Set random seed
        np.random.seed(random_state)
        
        print(f"💰 Financial Data Generator initialized:")
        print(f"   Samples: {n_samples}")
        print(f"   Fraud rate: {fraud_rate:.1%}")
        print(f"   Features: {len(self.feature_names)}")
    
    def generate_data(self):
        """
        Generate synthetic financial transaction dataset.
        
        Returns:
            tuple: (X, y) where X contains features and y contains labels
        """
        print("🔄 Generating synthetic transaction data...")
        
        # Calculate number of fraud and legitimate samples
        n_fraud = int(self.n_samples * self.fraud_rate)
        n_legit = self.n_samples - n_fraud
        
        print(f"   Legitimate transactions: {n_legit}")
        print(f"   Fraudulent transactions: {n_fraud}")
        
        # Generate legitimate transactions
        X_legit = self._generate_legitimate_transactions(n_legit)
        y_legit = np.zeros(n_legit)
        
        # Generate fraudulent transactions
        X_fraud = self._generate_fraudulent_transactions(n_fraud)
        y_fraud = np.ones(n_fraud)
        
        # Combine and shuffle
        X = np.vstack([X_legit, X_fraud])
        y = np.hstack([y_legit, y_fraud])
        
        # Shuffle the dataset
        shuffle_idx = np.random.permutation(len(X))
        X = X[shuffle_idx]
        y = y[shuffle_idx]
        
        print(f"✅ Generated {self.n_samples} transactions with {len(self.feature_names)} features")
        
        return X, y
    
    def _generate_legitimate_transactions(self, n_samples):
        """
        Generate legitimate transaction patterns.
        
        Args:
            n_samples (int): Number of legitimate samples to generate
            
        Returns:
            numpy.ndarray: Feature matrix for legitimate transactions
        """
        features = []
        
        for _ in range(n_samples):
            # Transaction amount: mostly small to medium amounts
            # Log-normal distribution for realistic transaction amounts
            amount = np.random.lognormal(mean=3.0, sigma=1.2)
            amount = np.clip(amount, 1.0, 10000.0)  # Reasonable range
            
            # Transaction hour: business hours weighted higher
            # Higher probability during business hours (9 AM - 6 PM)
            if np.random.random() < 0.7:
                hour = np.random.normal(13.5, 2.5)  # Around 1:30 PM
            else:
                hour = np.random.uniform(0, 24)
            hour = int(np.clip(hour, 0, 23))
            
            # Merchant risk score: legitimate merchants have lower risk scores
            merchant_risk = np.random.beta(2, 8)  # Skewed towards low risk
            merchant_risk = np.clip(merchant_risk, 0.0, 1.0)
            
            # User age: normal distribution around typical banking age
            user_age = np.random.normal(42, 15)
            user_age = np.clip(user_age, 18, 80)
            
            # Transaction frequency: moderate frequency for normal users
            freq_24h = np.random.poisson(3)  # Average 3 transactions per day
            freq_24h = np.clip(freq_24h, 0, 20)
            
            features.append([amount, hour, merchant_risk, user_age, freq_24h])
        
        return np.array(features)
    
    def _generate_fraudulent_transactions(self, n_samples):
        """
        Generate fraudulent transaction patterns.
        
        Args:
            n_samples (int): Number of fraudulent samples to generate
            
        Returns:
            numpy.ndarray: Feature matrix for fraudulent transactions
        """
        features = []
        
        for _ in range(n_samples):
            # Fraudulent patterns:
            fraud_type = np.random.choice(['high_amount', 'unusual_time', 'high_frequency', 'risky_merchant'])
            
            if fraud_type == 'high_amount':
                # High-value transactions (potential card theft)
                amount = np.random.lognormal(mean=6.0, sigma=1.0)  # Higher amounts
                amount = np.clip(amount, 500.0, 50000.0)
                
                # Normal time patterns
                if np.random.random() < 0.6:
                    hour = np.random.normal(13.5, 3.0)
                else:
                    hour = np.random.uniform(0, 24)
                hour = int(np.clip(hour, 0, 23))
                
                # Moderate risk merchants
                merchant_risk = np.random.beta(3, 5)
                
                # Normal age
                user_age = np.random.normal(40, 12)
                
                # Low frequency (single large theft)
                freq_24h = np.random.poisson(1.5)
                
            elif fraud_type == 'unusual_time':
                # Late night/early morning transactions
                amount = np.random.lognormal(mean=4.0, sigma=1.5)
                amount = np.clip(amount, 50.0, 5000.0)
                
                # Unusual hours (late night/early morning)
                if np.random.random() < 0.5:
                    hour = np.random.randint(23, 24) if np.random.random() < 0.5 else np.random.randint(0, 6)
                else:
                    hour = np.random.randint(22, 24) if np.random.random() < 0.5 else np.random.randint(0, 8)
                
                # Higher risk merchants (ATMs, convenience stores)
                merchant_risk = np.random.beta(5, 3)
                
                # Variable age
                user_age = np.random.normal(38, 18)
                
                # Moderate frequency
                freq_24h = np.random.poisson(2.5)
                
            elif fraud_type == 'high_frequency':
                # Multiple small transactions (testing stolen card)
                amount = np.random.lognormal(mean=2.5, sigma=0.8)
                amount = np.clip(amount, 10.0, 500.0)
                
                # Any time
                hour = np.random.randint(0, 24)
                
                # Mixed risk merchants
                merchant_risk = np.random.uniform(0.2, 0.8)
                
                # Normal age
                user_age = np.random.normal(35, 14)
                
                # High frequency (card testing)
                freq_24h = np.random.poisson(8) + 5  # At least 5, average 13
                
            else:  # risky_merchant
                # Transactions at high-risk merchants
                amount = np.random.lognormal(mean=4.5, sigma=1.8)
                amount = np.clip(amount, 100.0, 15000.0)
                
                # Any time, but slightly favor off-hours
                if np.random.random() < 0.4:
                    hour = np.random.choice([*range(20, 24), *range(0, 7)])
                else:
                    hour = np.random.randint(0, 24)
                
                # High-risk merchants
                merchant_risk = np.random.beta(7, 2)  # Skewed towards high risk
                merchant_risk = np.clip(merchant_risk, 0.4, 1.0)
                
                # Variable age
                user_age = np.random.normal(41, 16)
                
                # Moderate to high frequency
                freq_24h = np.random.poisson(4) + 1
            
            # Apply constraints
            user_age = np.clip(user_age, 18, 80)
            merchant_risk = np.clip(merchant_risk, 0.0, 1.0)
            freq_24h = np.clip(freq_24h, 0, 50)
            
            features.append([amount, hour, merchant_risk, user_age, freq_24h])
        
        return np.array(features)
    
    def generate_sample_transaction(self, is_fraud=False):
        """
        Generate a single sample transaction for testing.
        
        Args:
            is_fraud (bool): Whether to generate a fraudulent transaction
            
        Returns:
            dict: Dictionary containing transaction features
        """
        if is_fraud:
            features = self._generate_fraudulent_transactions(1)[0]
        else:
            features = self._generate_legitimate_transactions(1)[0]
        
        return {
            'transaction_amount': features[0],
            'transaction_hour': int(features[1]),
            'merchant_risk_score': features[2],
            'user_age': features[3],
            'transaction_frequency_24h': int(features[4]),
            'is_fraud': is_fraud
        }
    
    def get_feature_info(self):
        """
        Get detailed information about the generated features.
        
        Returns:
            dict: Dictionary containing feature descriptions and ranges
        """
        return {
            'transaction_amount': {
                'description': 'Transaction amount in USD',
                'type': 'continuous',
                'range': 'Legitimate: $1-$10K (log-normal), Fraud: varies by pattern',
                'fraud_patterns': 'High amounts for theft, small amounts for testing'
            },
            'transaction_hour': {
                'description': 'Hour of day when transaction occurred (0-23)',
                'type': 'discrete',
                'range': '0-23',
                'fraud_patterns': 'Unusual hours (late night/early morning) more suspicious'
            },
            'merchant_risk_score': {
                'description': 'Risk score of the merchant (0.0 = low risk, 1.0 = high risk)',
                'type': 'continuous',
                'range': '0.0-1.0',
                'fraud_patterns': 'Higher scores indicate riskier merchants'
            },
            'user_age': {
                'description': 'Age of the user making the transaction',
                'type': 'continuous',
                'range': '18-80 years',
                'fraud_patterns': 'Age patterns vary by fraud type'
            },
            'transaction_frequency_24h': {
                'description': 'Number of transactions in the last 24 hours',
                'type': 'discrete',
                'range': '0-50',
                'fraud_patterns': 'Very high frequency may indicate card testing'
            }
        }
    
    def get_dataset_summary(self, X, y):
        """
        Generate a summary of the created dataset.
        
        Args:
            X (array): Feature matrix
            y (array): Labels
            
        Returns:
            dict: Dataset summary statistics
        """
        df = pd.DataFrame(X, columns=self.feature_names)
        df['is_fraud'] = y
        
        summary = {
            'total_samples': len(df),
            'fraud_samples': int(y.sum()),
            'legitimate_samples': int(len(y) - y.sum()),
            'fraud_rate': y.mean(),
            'feature_stats': {}
        }
        
        for feature in self.feature_names:
            feature_stats = {
                'mean': df[feature].mean(),
                'std': df[feature].std(),
                'min': df[feature].min(),
                'max': df[feature].max(),
                'fraud_mean': df[df['is_fraud'] == 1][feature].mean(),
                'legit_mean': df[df['is_fraud'] == 0][feature].mean()
            }
            summary['feature_stats'][feature] = feature_stats
        
        return summary
