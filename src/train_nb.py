# src/train_nb.py
import pandas as pd
import numpy as np
from sklearn.naive_bayes import GaussianNB, CategoricalNB
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import pickle
import os
from pathlib import Path

class InsuranceNaiveBayesModel:
    """Mô hình Naïve Bayes dự đoán khả năng mua bảo hiểm"""

    def __init__(self, data_path=None):
        if data_path is None:
            # Tìm thư mục project (BTL_TTNT_XLA)
            current_dir = Path(__file__).parent
            project_dir = current_dir.parent
            data_path = str(project_dir / 'data' / 'dataset.csv')

        self.data_path = data_path
        self.model = None
        self.label_encoders = {}
        self.scaler = None
        self.feature_columns = None
        self.target_column = 'buy_insurance'

    def load_and_prepare_data(self):
        """Load và chuẩn bị dữ liệu"""
        df = pd.read_csv(self.data_path)

        # Các cột categorical
        categorical_cols = ['gender', 'location', 'vehicle_type', 'car_usage_purpose']
        numeric_cols = ['age', 'income', 'driving_experience', 'car_value', 'car_age',
                       'mileage', 'accident_history', 'violation_count',
                       'maintenance_frequency', 'previous_insurance', 'claim_history']

        # Encoding categorical features
        for col in categorical_cols:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            self.label_encoders[col] = le

        # Tách features và target
        self.feature_columns = numeric_cols + categorical_cols
        X = df[self.feature_columns]
        y = df[self.target_column]

        return X, y, df

    def train(self, test_size=0.2, random_state=42):
        """Huấn luyện mô hình"""
        X, y, df = self.load_and_prepare_data()

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )

        # Huấn luyện Gaussian Naive Bayes
        self.model = GaussianNB()
        self.model.fit(X_train, y_train)

        # Dự đoán trên tập test
        y_pred = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test)

        # Đánh giá mô hình
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, average='weighted'),
            'recall': recall_score(y_test, y_pred, average='weighted'),
            'f1': f1_score(y_test, y_pred, average='weighted'),
            'confusion_matrix': confusion_matrix(y_test, y_pred)
        }

        print("=" * 50)
        print("KẾT QUẢ HUẤN LUYỆN NAIVE BAYES")
        print("=" * 50)
        print(f"Độ chính xác (Accuracy): {metrics['accuracy']:.4f}")
        print(f"Độ chính xác từng lớp (Precision): {metrics['precision']:.4f}")
        print(f"Khả năng phát hiện (Recall): {metrics['recall']:.4f}")
        print(f"F1-Score: {metrics['f1']:.4f}")
        print("\nMa trận nhầm lẫn:")
        print(metrics['confusion_matrix'])
        print("=" * 50)

        return metrics

    def predict(self, input_data):
        """
        Dự đoán khả năng mua bảo hiểm
        input_data: dict với các features
        """
        if self.model is None:
            raise ValueError("Mô hình chưa được huấn luyện. Hãy gọi train() trước.")

        # Chuẩn bị dữ liệu
        sample = pd.DataFrame([input_data])

        # Encode categorical features
        for col in self.label_encoders:
            if col in sample.columns:
                try:
                    sample[col] = self.label_encoders[col].transform(sample[col])
                except:
                    # Nếu giá trị không trong training set, dùng giá trị mặc định
                    sample[col] = 0

        # Chắc chắn các cột theo đúng thứ tự
        X = sample[self.feature_columns]

        # Dự đoán
        prediction = self.model.predict(X)[0]
        prediction_proba = self.model.predict_proba(X)[0]

        return {
            'prediction': int(prediction),
            'probability_no': float(prediction_proba[0]),
            'probability_yes': float(prediction_proba[1]) if len(prediction_proba) > 1 else 0.0
        }

    def save_model(self, model_path=None, encoders_path=None):
        """Lưu mô hình"""
        if model_path is None:
            current_dir = Path(__file__).parent
            project_dir = current_dir.parent
            model_path = str(project_dir / 'models' / 'insurance_nb_model.pkl')

        if encoders_path is None:
            current_dir = Path(__file__).parent
            project_dir = current_dir.parent
            encoders_path = str(project_dir / 'models' / 'label_encoders.pkl')

        os.makedirs(os.path.dirname(model_path), exist_ok=True)

        with open(model_path, 'wb') as f:
            pickle.dump(self.model, f)

        with open(encoders_path, 'wb') as f:
            pickle.dump({
                'encoders': self.label_encoders,
                'feature_columns': self.feature_columns
            }, f)

        print(f"Mô hình đã lưu tại: {model_path}")
        print(f"Label encoders đã lưu tại: {encoders_path}")

    def load_model(self, model_path=None, encoders_path=None):
        """Load mô hình"""
        if model_path is None:
            current_dir = Path(__file__).parent
            project_dir = current_dir.parent
            model_path = str(project_dir / 'models' / 'insurance_nb_model.pkl')

        if encoders_path is None:
            current_dir = Path(__file__).parent
            project_dir = current_dir.parent
            encoders_path = str(project_dir / 'models' / 'label_encoders.pkl')

        with open(model_path, 'rb') as f:
            self.model = pickle.load(f)

        with open(encoders_path, 'rb') as f:
            data = pickle.load(f)
            self.label_encoders = data['encoders']
            self.feature_columns = data['feature_columns']

        print("Mô hình đã được load")


if __name__ == '__main__':
    # Huấn luyện mô hình
    model = InsuranceNaiveBayesModel()
    metrics = model.train()
    model.save_model()

    # Test dự đoán
    test_input = {
        'age': 35,
        'gender': 'male',
        'income': 60,
        'location': 'HCM',
        'driving_experience': 10,
        'car_value': 1500,
        'car_age': 5,
        'mileage': 100000,
        'vehicle_type': 'sedan',
        'car_usage_purpose': 'work',
        'accident_history': 1,
        'violation_count': 2,
        'maintenance_frequency': 2,
        'previous_insurance': 1,
        'claim_history': 0
    }

    result = model.predict(test_input)
    print(f"\nDự đoán: {'CÓ MUA' if result['prediction'] == 1 else 'KHÔNG MUA'}")
    print(f"Xác suất không mua: {result['probability_no']:.2%}")
    print(f"Xác suất mua: {result['probability_yes']:.2%}")

