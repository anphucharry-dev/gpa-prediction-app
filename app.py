import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder, PolynomialFeatures
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings

warnings.filterwarnings('ignore')

# ---------------------------------------------------------
# CẤU HÌNH GIAO DIỆN WEB STREAMLIT
# ---------------------------------------------------------
st.set_page_config(page_title="Dự đoán GPA theo Thói quen học tập", page_icon="🎓", layout="wide")

plt.rcParams['figure.figsize'] = (10, 6)
plt.style.use('seaborn-v0_8-whitegrid')

# ---------------------------------------------------------
# CÁC HÀM XỬ LÝ DỮ LIỆU & HUẤN LUYỆN (CÓ CACHE)
# Sử dụng @st.cache_resource để không phải train lại mô hình mỗi lần click
# ---------------------------------------------------------
def clean_self_reported_data(df):
    df_cleaned = df[
        (df['GPA'] >= 0) & (df['GPA'] <= 4.0) &
        (df['Study_Hours_Per_Week'] <= 168) &
        (df['Sleep_Hours'] >= 0) & (df['Sleep_Hours'] <= 24) &
        (df['Social_Media_Hours'] <= 24)
    ]
    
    def remove_outliers(data, col):
        Q1 = data[col].quantile(0.25)
        Q3 = data[col].quantile(0.75)
        IQR = Q3 - Q1
        return data[(data[col] >= (Q1 - 1.5 * IQR)) & (data[col] <= (Q3 + 1.5 * IQR))]

    df_cleaned = remove_outliers(df_cleaned, 'Study_Hours_Per_Week')
    df_cleaned = remove_outliers(df_cleaned, 'Social_Media_Hours')
    return df_cleaned

@st.cache_resource
def load_and_train_model(uploaded_file):
    try:
        if uploaded_file.name.endswith('.csv'):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)
    except Exception as e:
        return None, None, str(e)

    # Đổi tên cột
    df.columns = [
        'Timestamp', 'Study_Hours_Per_Week', 'Current_Subjects', 'Part_Time_Job', 
        'Sleep_Hours', 'Club_Participation', 'Attendance_Percent', 'Study_Style', 
        'Social_Media_Hours', 'GPA'
    ]
    df = df.drop('Timestamp', axis=1)
    
    initial_count = len(df)
    df = clean_self_reported_data(df).dropna()
    clean_count = len(df)

    X = df.drop('GPA', axis=1)
    y = df['GPA']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    numeric_features = ['Study_Hours_Per_Week', 'Current_Subjects', 'Sleep_Hours', 'Social_Media_Hours']
    numeric_transformer = Pipeline(steps=[
        ('scaler', StandardScaler()),
        ('poly', PolynomialFeatures(degree=2, include_bias=False)) 
    ])

    ordinal_features = ['Part_Time_Job', 'Attendance_Percent']
    job_cats = ['không đi làm', 'Có đi làm dưới 20h/tuần', 'Có đi làm trên 20h/tuần']
    att_cats = ['Dưới 50%', '50-80%', 'Trên 80%']
    ordinal_transformer = Pipeline(steps=[
        ('ordinal', OrdinalEncoder(categories=[job_cats, att_cats]))
    ])

    nominal_features = ['Club_Participation', 'Study_Style']
    nominal_transformer = Pipeline(steps=[
        ('onehot', OneHotEncoder(drop='first', sparse_output=False))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('ord', ordinal_transformer, ordinal_features),
            ('nom', nominal_transformer, nominal_features)
        ])

    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('model', Ridge())
    ])

    param_grid = {'model__alpha': [0.01, 0.1, 1.0, 10.0, 100.0]}
    grid_search = GridSearchCV(pipeline, param_grid, cv=5, scoring='neg_mean_squared_error', n_jobs=-1)
    grid_search.fit(X_train, y_train)
    best_pipeline = grid_search.best_estimator_

    y_pred = best_pipeline.predict(X_test)
    y_pred = np.clip(y_pred, 0.0, 4.0)

    metrics = {
        'mae': mean_absolute_error(y_test, y_pred),
        'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
        'r2': r2_score(y_test, y_pred)
    }
    
    eval_data = (y_test, y_pred)

    return best_pipeline, df, metrics, eval_data, initial_count, clean_count

# ---------------------------------------------------------
# CẤU TRÚC GIAO DIỆN CHÍNH
# ---------------------------------------------------------
st.title("🎓 Hệ thống Phân tích & Dự đoán GPA")
st.markdown("""
Ứng dụng sử dụng thuật toán **Ridge Regression** kết hợp kỹ thuật **Polynomial Features** để dự đoán Điểm trung bình (GPA) dựa trên thói quen sinh hoạt và học tập của sinh viên.
""")

# THANH BÊN (SIDEBAR)
st.sidebar.header("📁 Tải dữ liệu huấn luyện")
uploaded_file = st.sidebar.file_uploader("Tải lên file Excel/CSV của bạn", type=['xlsx', 'csv'])

if uploaded_file is None:
    st.info("Vui lòng tải lên file dữ liệu khảo sát (Excel hoặc CSV) ở thanh bên trái để khởi động hệ thống.")
else:
    with st.spinner("Đang xử lý dữ liệu và huấn luyện mô hình..."):
        model, df, metrics, eval_data, initial_count, clean_count = load_and_train_model(uploaded_file)
    
    if model is None:
        st.error("Lỗi khi đọc file. Vui lòng kiểm tra lại định dạng dữ liệu.")
    else:
        # TẠO MENU ĐIỀU HƯỚNG
        tab1, tab2, tab3 = st.tabs(["📊 Khám phá Dữ liệu (EDA)", "⚙️ Đánh giá Mô hình", "🔮 Ứng dụng Dự đoán"])

        # TAB 1: EDA
        with tab1:
            st.header("1. Tổng quan Dữ liệu & Xử lý Bias")
            col1, col2 = st.columns(2)
            col1.metric("Tổng số mẫu ban đầu", initial_count)
            col2.metric("Số mẫu hợp lệ (sau khi lọc Bias/Outliers)", clean_count)
            
            st.subheader("Phân phối điểm GPA")
            fig1, ax1 = plt.subplots(figsize=(8, 4))
            sns.histplot(df['GPA'], bins=20, kde=True, color='royalblue', ax=ax1)
            ax1.set_title('Distribution of Student GPA')
            ax1.set_xlabel('GPA')
            st.pyplot(fig1)

            st.subheader("Ma trận Tương quan (Correlation Matrix)")
            numeric_cols = ['Study_Hours_Per_Week', 'Current_Subjects', 'Sleep_Hours', 'Social_Media_Hours', 'GPA']
            fig2, ax2 = plt.subplots(figsize=(8, 5))
            sns.heatmap(df[numeric_cols].corr(), annot=True, cmap='RdBu', fmt=".2f", vmin=-1, vmax=1, center=0, ax=ax2)
            st.pyplot(fig2)

        # TAB 2: EVALUATION
        with tab2:
            st.header("2. Kết quả Đánh giá Mô hình (Tập Kiểm thử)")
            
            m_col1, m_col2, m_col3 = st.columns(3)
            m_col1.metric("MAE (Sai số tuyệt đối)", f"{metrics['mae']:.4f}")
            m_col2.metric("RMSE (Sai số bình phương)", f"{metrics['rmse']:.4f}")
            m_col3.metric("R² Score", f"{metrics['r2']:.4f}")

            st.subheader("So sánh: Thực tế vs Dự đoán")
            y_test, y_pred = eval_data
            fig3, ax3 = plt.subplots(figsize=(8, 5))
            ax3.scatter(y_test, y_pred, alpha=0.7, color='teal', edgecolors='w', s=80)
            min_val, max_val = min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())
            ax3.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')
            ax3.set_xlabel('Actual GPA')
            ax3.set_ylabel('Predicted GPA')
            ax3.legend()
            st.pyplot(fig3)

            st.subheader("Top 10 Đặc trưng Quan trọng nhất (Feature Importance)")
            try:
                feature_names = model.named_steps['preprocessor'].get_feature_names_out()
                coefs = model.named_steps['model'].coef_
                importance_df = pd.DataFrame({'Feature': feature_names, 'Importance': coefs})
                importance_df['Abs_Importance'] = importance_df['Importance'].abs()
                top_10 = importance_df.sort_values(by='Abs_Importance', ascending=False).head(10)

                fig4, ax4 = plt.subplots(figsize=(10, 5))
                sns.barplot(x='Importance', y='Feature', data=top_10, palette='viridis', ax=ax4)
                ax4.axvline(x=0, color='black', linestyle='-')
                st.pyplot(fig4)
            except Exception as e:
                st.warning("Không thể trích xuất Feature Importance.")

        # TAB 3: PREDICTION APP
        with tab3:
            st.header("3. Ứng dụng Dự đoán GPA cá nhân")
            st.write("Nhập các thông tin thói quen học tập của bạn để xem mức GPA dự kiến.")

            with st.form("prediction_form"):
                col_a, col_b = st.columns(2)
                
                with col_a:
                    st_hours = st.number_input("1. Số giờ tự học mỗi tuần", min_value=0.0, max_value=168.0, value=15.0, step=1.0)
                    subs = st.number_input("2. Số môn học kỳ này", min_value=1, max_value=20, value=5, step=1)
                    sl_hours = st.number_input("3. Thời gian ngủ mỗi ngày (giờ)", min_value=0.0, max_value=24.0, value=7.5, step=0.5)
                    sm_hours = st.number_input("4. Số giờ dùng MXH mỗi ngày (giờ)", min_value=0.0, max_value=24.0, value=3.0, step=0.5)

                with col_b:
                    job_status = st.selectbox("5. Tình trạng đi làm thêm", ['không đi làm', 'Có đi làm dưới 20h/tuần', 'Có đi làm trên 20h/tuần'])
                    att_status = st.selectbox("6. Tỷ lệ tham gia buổi học", ['Dưới 50%', '50-80%', 'Trên 80%'], index=2)
                    style_status = st.selectbox("7. Phong cách học tập", ['Tự học một mình', 'Học nhóm', 'Kết hợp cả hai'])
                    club_choice = st.radio("8. Tham gia Câu lạc bộ/Đội/Nhóm?", ["Không", "Có"])

                submitted = st.form_submit_button("Tiến hành Dự đoán")

            if submitted:
                # Định dạng dữ liệu đầu vào cho Pipeline
                user_data = pd.DataFrame([[
                    st_hours, subs, job_status, sl_hours, club_choice, att_status, style_status, sm_hours
                ]], columns=[
                    'Study_Hours_Per_Week', 'Current_Subjects', 'Part_Time_Job', 'Sleep_Hours', 
                    'Club_Participation', 'Attendance_Percent', 'Study_Style', 'Social_Media_Hours'
                ])

                prediction = model.predict(user_data)[0]
                prediction = max(0.0, min(4.0, prediction)) # Giới hạn 0 - 4.0
                
                st.success(f"### 🎉 Kết quả: Dự kiến GPA của bạn là khoảng **{prediction:.2f} / 4.0**")
                st.balloons()