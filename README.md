# 🚀 Ứng dụng Dự đoán Rủi ro Tín dụng (Credit Risk Prediction)

## 📝 Bài làm về gì
Ứng dụng này xây dựng một mô hình **dự đoán rủi ro tín dụng** dựa trên bộ dữ liệu `cs-training.csv`.  
Mục tiêu là phân loại khách hàng thành **có rủi ro** hoặc **không rủi ro** tín dụng, giúp ngân hàng/đơn vị tài chính đưa ra quyết định cho vay hợp lý.

Ứng dụng bao gồm:
- Huấn luyện mô hình **XGBoost** với xử lý **mất cân bằng dữ liệu**.
- Lưu mô hình và triển khai thông qua **Flask API**.
- Giao diện web đơn giản cho phép người dùng nhập thông tin và nhận dự đoán xác suất rủi ro tín dụng.

## ⚙️ Sử dụng công nghệ, thuật toán, ngôn ngữ lập trình gì
- **Ngôn ngữ**: Python 3.12
- **Framework backend**: Flask + Flask-CORS (triển khai API)
- **Frontend**: HTML/CSS/JavaScript (giao diện nhập dữ liệu, gọi API)
- **Thuật toán chính**: XGBoost (Gradient Boosting Tree)  
- **Tiền xử lý**: SimpleImputer (điền giá trị thiếu), StandardScaler (chuẩn hóa dữ liệu)
- **Xử lý mất cân bằng**: Tham số `scale_pos_weight` trong XGBoost và có thể tích hợp `imbalanced-learn`
- **Tối ưu tham số**: RandomizedSearchCV (scikit-learn)
- **Đánh giá**: ROC-AUC, Classification Report, Confusion Matrix
- **Giải thích mô hình (optional)**: SHAP values
- **Lưu mô hình**: joblib

## 🖼️ Một số giao diện cơ bản
Giao diện chính của ứng dụng web (file `templates/index.html`) cho phép người dùng nhập các thông tin sau:
- RevolvingUtilizationOfUnsecuredLines  
- Age  
- NumberOfTime30-59DaysPastDueNotWorse  
- DebtRatio  
- MonthlyIncome  
- NumberOfOpenCreditLinesAndLoans  
- NumberOfTimes90DaysLate  
- NumberRealEstateLoansOrLines  
- NumberOfTime60-89DaysPastDueNotWorse  
- NumberOfDependents  

Sau khi nhấn nút **"Dự đoán"**, ứng dụng sẽ hiển thị xác suất:
- **Xác suất lớp 0 (Không rủi ro)**  
- **Xác suất lớp 1 (Rủi ro)**  

📸 *Ảnh minh họa giao diện:*

<img width="1019" height="864" alt="image" src="https://github.com/user-attachments/assets/0b8e4a3c-6034-4069-8876-b084ab03c1ac" />

