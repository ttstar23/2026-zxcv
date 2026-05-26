import streamlit as st
import pandas as pd
import pickle
import numpy as np

# 1. 페이지 설정 (웹 브라우저 탭 아이콘 및 타이틀)
st.set_page_config(
    page_title="폐암 환자 군집 분석 시스템",
    page_icon="🫁",
    layout="centered"
)

# 2. 스타일링을 위한 맞춤형 CSS 정의
st.markdown("""
    <style>
    .main-title {
        font-size: 32px;
        font-weight: bold;
        color: #1E3A8A;
        text-align: center;
        margin-bottom: 5px;
    }
    .sub-title {
        font-size: 16px;
        color: #6B7280;
        text-align: center;
        margin-bottom: 30px;
    }
    .result-card {
        padding: 20px;
        border-radius: 10px;
        margin-top: 20px;
        font-size: 18px;
        font-weight: bold;
    }
    </style>
""", unsafe_allow_html=True)

# 3. 모델, 스케일러, CSV 데이터 불러오기
@st.cache_resource
def load_data_and_models():
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    with open('kmeans_model.pkl', 'rb') as f:
        model = pickle.load(f)
    df = pd.read_csv('lung_cancer_clustered.csv')
    return scaler, model, df

scaler, model, df = load_data_and_models()

# 4. 상단 헤더 UI
st.markdown('<div class="main-title">🫁 폐암 환자 데이터 군집 분석</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">AI 기반 K-Means 알고리즘을 활용한 환자 상태 그룹화 시스템</div>', unsafe_allow_html=True)

# 5. 사이드바 - 대시보드 데이터 확인용
st.sidebar.markdown("### 📊 데이터 센터")
if st.sidebar.checkbox("전체 환자 데이터베이스 보기"):
    st.sidebar.dataframe(df, use_container_width=True)
    
    # 간단한 데이터 통계 요약
    st.sidebar.markdown("---")
    st.sidebar.markdown("**군집별 환자 수 비율**")
    st.sidebar.bar_chart(df['cluster'].value_counts())

# 6. 메인 입력 폼 레이아웃 (카드 스타일 내부 배치 느낌으로 분할)
st.markdown("### 🩺 신규 환자 검진 정보 입력")
with st.container(border=True):
    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input("👨‍⚕️ 환자 나이 (세)", min_value=1, max_value=100, value=40, step=1)
        areaq = st.slider("🏡 지역 환경 점수 (1-10)", min_value=1, max_value=10, value=5)
    with col2:
        smoke = st.number_input("🚬 일일 흡연량 (개비)", min_value=0, max_value=50, value=15, step=1)
        alcohol = st.slider("🍺 음주 빈도 점수 (0-10)", min_value=0, max_value=10, value=3)

st.write("") # 공백 추가

# 7. 예측 버튼 및 애니메이션 효과
if st.button("🚀 AI 환자 분석 시작", use_container_width=True, type="primary"):
    with st.spinner('환자의 데이터를 기반으로 군집 유형을 분석하고 있습니다...'):
        # 입력 데이터를 데이터프레임으로 변환
        new_patient = pd.DataFrame([[age, smoke, areaq, alcohol]], 
                                   columns=['나이', '흡연량', '지역점수', '알코올'])
        
        # 스케일러 변환 후 예측
        new_patient_scaled = scaler.transform(new_patient)
        pred_cluster = model.predict(new_patient_scaled)[0]
        
    st.markdown("---")
    st.markdown("### 🔮 분석 결과 리포트")
    
    # 4개 지표를 이쁘게 요약해서 상단에 보여주기
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("입력 나이", f"{age}세")
    m2.metric("흡연량", f"{smoke}개비")
    m3.metric("지역점수", f"{areaq}점")
    m4.metric("알코올", f"{alcohol}점")
    
    # 코랩의 crosstab 결과에 맞춘 군집별 커스텀 디자인 카드 출력
    if pred_cluster == 0:
        st.success(f"### 🎉 분석 결과: {pred_cluster}번 군集 (안전 정상군)")
        st.info("💡 **그룹 종합 특징:**\n\n상대적으로 나이가 젊고 흡연량이 보통 수준인 그룹입니다. 현재 제공된 데이터베이스상 **폐암 발병 환자가 전혀 없는** 가장 안전한 상태의 클러스터입니다.")
        
    elif pred_cluster == 1:
        st.error(f"### ⚠️ 분석 결과: {pred_cluster}번 군集 (폐암 고위험군)")
        st.warning("💡 **그룹 종합 특징:**\n\n연령대가 높으며, 흡연량과 알코올 섭취량이 압도적으로 높은 그룹입니다. 데이터 분석 결과 **해당 그룹의 대다수에게서 폐암이 진단**되었으므로, 즉각적인 종합 정기 검진과 금연이 강력히 권장됩니다.")
        
    elif pred_cluster == 2:
        st.warning(f"### ⚡ 분석 결과: {pred_cluster}번 군集 (중간 위험 잠재군)")
        st.info("💡 **그룹 종합 특징:**\n\n연령층은 보통이나 흡연량이 매우 적은 편에 속합니다. 다만, 일부 환자에게서 폐암이 발견된 '혼합형 그룹'이므로 완벽한 안심보다는 지속적인 추적 관찰이 필요합니다.")
        
    elif pred_cluster == 3:
        st.success(f"### 🍀 분석 결과: {pred_cluster}번 군集 (환경 우수 정상군)")
        st.info("💡 **그룹 종합 특징:**\n\n거주 지역의 환경 점수가 매우 높고 음주를 거의 하지 않는 깨끗한 성향의 그룹입니다. 데이터 상 **폐암 발병 이력이 없는 안전군**에 속합니다.")