# src/predict.py
import pandas as pd
import pickle
import os
from pathlib import Path

class InsurancePredictor:
    """Class để dự đoán khả năng mua bảo hiểm từ mô hình đã huấn luyện"""

    def __init__(self, model_path=None, encoders_path=None):
        if model_path is None:
            current_dir = Path(__file__).parent
            project_dir = current_dir.parent
            model_path = str(project_dir / 'models' / 'insurance_nb_model.pkl')

        if encoders_path is None:
            current_dir = Path(__file__).parent
            project_dir = current_dir.parent
            encoders_path = str(project_dir / 'models' / 'label_encoders.pkl')

        self.model_path = model_path
        self.encoders_path = encoders_path
        self.model = None
        self.label_encoders = {}
        self.feature_columns = None
        self._load_model()

    def _load_model(self):
        """Load mô hình từ file"""
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Mô hình không tìm thấy: {self.model_path}")

        if not os.path.exists(self.encoders_path):
            raise FileNotFoundError(f"Label encoders không tìm thấy: {self.encoders_path}")

        with open(self.model_path, 'rb') as f:
            self.model = pickle.load(f)

        with open(self.encoders_path, 'rb') as f:
            data = pickle.load(f)
            self.label_encoders = data['encoders']
            self.feature_columns = data['feature_columns']

    def predict(self, input_data):
        """
        Dự đoán khả năng mua bảo hiểm

        Args:
            input_data (dict): Dictionary chứa các features

        Returns:
            dict: Kết quả dự đoán
        """
        # Chuẩn bị dữ liệu
        sample = pd.DataFrame([input_data])

        # Encode categorical features
        for col in self.label_encoders:
            if col in sample.columns:
                try:
                    sample[col] = self.label_encoders[col].transform(sample[col].astype(str))
                except:
                    sample[col] = 0

        # Chắc chắn các cột theo đúng thứ tự
        X = sample[self.feature_columns]

        # Dự đoán
        prediction = self.model.predict(X)[0]
        prediction_proba = self.model.predict_proba(X)[0]

        return {
            'prediction': int(prediction),
            'label': 'CÓ MUA BẢOHIỂM' if prediction == 1 else 'KHÔNG MUA BẢOHIỂM',
            'probability_no': float(prediction_proba[0]),
            'probability_yes': float(prediction_proba[1]) if len(prediction_proba) > 1 else 0.0,
            'confidence': float(max(prediction_proba))
        }

    def predict_batch(self, data_list):
        """
        Dự đoán cho nhiều samples

        Args:
            data_list (list): List của dicts

        Returns:
            list: List kết quả dự đoán
        """
        results = []
        for data in data_list:
            results.append(self.predict(data))
        return results

    def get_feature_columns(self):
        """Trả về danh sách các cột features"""
        return self.feature_columns

    def get_categorical_features(self):
        """Trả về danh sách các features categorical"""
        return list(self.label_encoders.keys())


# Hàm tiện ích
def load_predictor():
    """Load predictor với đường dẫn mặc định"""
    try:
        return InsurancePredictor()
    except FileNotFoundError as e:
        print(f"Lỗi: {e}")
        print("Vui lòng huấn luyện mô hình trước bằng train_nb.py")
        return None


def load_model_and_predict(input_data):
    """
    Hàm tiện ích để load mô hình và thực hiện dự đoán

    Args:
        input_data (dict): Dictionary chứa các features sau:
            - age: Tuổi
            - gender: Giới tính (male/female)
            - income: Thu nhập
            - location: Địa điểm
            - driving_experience: Kinh nghiệm lái xe
            - car_value: Giá trị xe
            - car_age: Tuổi xe
            - mileage: Số km
            - vehicle_type: Loại xe
            - car_usage_purpose: Mục đích sử dụng
            - accident_history: Số tai nạn
            - violation_count: Số lần vi phạm
            - maintenance_frequency: Tần suất bảo dưỡng
            - previous_insurance: Đã mua bảo hiểm (0/1)
            - claim_history: Số lần claim

    Returns:
        tuple: (label, confidence_percentage)
    """
    try:
        predictor = load_predictor()
        if predictor is None:
            return "MÔ HÌNH CHƯA ĐƯỢC HUẤN LUYỆN", 0

        # Dự đoán
        result = predictor.predict(input_data)

        label = result['label']

        # Luôn trả về xác suất MUA (probability_yes)
        # probability_yes là xác suất của class 1 (MUA), dù dự đoán là gì
        confidence = result['probability_yes'] * 100

        return label, int(confidence)

    except Exception as e:
        return f"LỖI DỰ ĐOÁN: {str(e)}", 0


