import streamlit as st
import pandas as pd
import pickle
import numpy as np
import os

# 1. 페이지 설정
st.set_page_config(
    page_title="폐암 환자 군집 분석 시스템",
    page_icon="🫁",
    layout="wide"  # 가로로 넓게 배치
)

# 2. 메인 경로 설정 (경로 에러 방지)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 3. 모델 및 데이터 로드 (캐싱 처리)
@st.cache_resource
def load_data_and_models():
    scaler_path = os.path.join(BASE_DIR, 'scaler.pkl')
    model_path = os.path.join(BASE_DIR, 'kmeans_model.pkl')
    csv_path = os.path.join(BASE_DIR, 'lung_cancer_clustered.csv')
    
    with open(scaler_path, 'rb') as f:
        scaler = pickle.load(f)
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    df = pd.read_csv(csv_path)
    return scaler, model, df

try:
    scaler, model, df = load_data_and_models()
except FileNotFoundError as e:
    st.error(f"⚠️ 필수 파일이 누락되었습니다! (에러 내용: {e})")
    st.stop()

# 4. 상단 타이틀 UI
st.markdown("<h1 style='text-align: center; color: #1E3A8A;'>🫁 폐암 환자 데이터 군집 분석 대시보드</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #6B7280;'>AI 기반 K-Means 알고리즘을 활용한 환자 상태 그룹화 시스템</p>", unsafe_allow_html=True)
st.write("---")

# 5. 화면 분할 (왼쪽: 입력창 / 오른쪽: 그래프)
left_col, right_col = st.columns([1, 1.5])

with left_col:
    st.subheader("🩺 신규 환자 정보 입력")
    with st.container(border=True):
        age = st.number_input("👨‍⚕️ 환자 나이 (세)", min_value=1, max_value=100, value=40, step=1)
        smoke = st.number_input("🚬 일일 흡연량 (개비)", min_value=0, max_value=50, value=15, step=1)
        areaq = st.slider("🏡 지역 환경 점수 (1-10)", min_value=1, max_value=10, value=5)
        alcohol = st.slider("🍺 음주 빈도 점수 (0-10)", min_value=0, max_value=10, value=3)
        
        predict_btn = st.button("🚀 AI 환자 분석 시작", use_container_width=True, type="primary")

with right_col:
    st.subheader("📊 나이 vs 흡연량 군집 데이터 분포")
    
    # 내장 그래프용 전처리 (군집 번호를 '0번 군집' 형태로 변환해서 범주로 인식하게 만듦)
    df_chart = df.copy()
    df_chart['군집'] = df_chart['cluster'].astype(str) + "번 군집"
    
    # 외부 라이브러리(plotly, matplotlib) 필요 없는 Streamlit 내장 산점도
    st.scatter_chart(
        data=df_chart,
        x='나이',
        y='흡연량',
        color='군집',
        size=60
    )

# 6. 분석 결과 리포트 출력
if predict_btn:
    with st.spinner('환자의 데이터를 기반으로 군집 유형을 분석하고 있습니다...'):
        # 입력 데이터 변환 및 예측
        new_data = pd.DataFrame([[age, smoke, areaq, alcohol]], columns=['나이', '흡연량', '지역점수', '알코올'])
        new_scaled = scaler.transform(new_data)
        pred_cluster = model.predict(new_scaled)[0]
        
    st.write("---")
    st.subheader("🔮 AI 분석 결과 리포트")
    
    # 결과 지표 요약
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("입력 나이", f"{age}세")
    m2.metric("흡연량", f"{smoke}개비")
    m3.metric("지역점수", f"{areaq}점")
    m4.metric("알코올", f"{alcohol}점")
    
    st.write("")
    
    # 코랩의 크로스탭 결과 분석 매핑
    if pred_cluster == 0:
        st.success(f"### 🎉 분석 결과: {pred_cluster}번 군집 (안전 정상군)")
        st.info("💡 **그룹 종합 특징:**\n\n상대적으로 나이가 젊고 흡연량이 보통 수준인 그룹입니다. 현재 제공된 데이터베이스상 폐암 발병 환자가 전혀 없는 가장 안전한 상태의 클러스터입니다.")
    elif pred_cluster == 1:
        st.error(f"### ⚠️ 분석 결과: {pred_cluster}번 군집 (폐암 고위험군)")
        st.warning("💡 **그룹 종합 특징:**\n\n연령대가 높으며, 흡연량과 알코올 섭취량이 압도적으로 높은 그룹입니다. 데이터 분석 결과 해당 그룹의 대다수에게서 폐암이 진단되었으므로, 즉각적인 종합 정기 검진이 강력히 권장됩니다.")
    elif pred_cluster == 2:
        st.warning(f"### ⚡ 분석 결과: {pred_cluster}번 군집 (중간 위험 잠재군)")
        st.info("💡 **그룹 종합 특징:**\n\n연령층은 보통이나 흡연량이 매우 적은 편에 속합니다. 다만, 일부 환자에게서 폐암이 발견된 '혼합형 그룹'이므로 완벽한 안심보다는 지속적인 추적 관찰이 필요합니다.")
    elif pred_cluster == 3:
        st.success(f"### 🍀 분석 결과: {pred_cluster}번 군집 (환경 우수 정상군)")
        st.info("💡 **그룹 종합 특징:**\n\n거주 지역의 환경 점수가 매우 높고 음주를 거의 하지 않는 깨끗한 성향의 그룹입니다. 데이터 상 폐암 발병 이력이 없는 안전군에 속합니다.")

# 사이드바 데이터 확인
if st.sidebar.checkbox("전체 환자 데이터베이스 보기"):
    st.sidebar.dataframe(df, use_container_width=True)