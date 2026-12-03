import streamlit as st
import pandas as pd
import numpy as np
import statsmodels.api as sm
import plotly.express as px

st.set_page_config(page_title="계절별 미세먼지 회귀분석", layout="wide")

st.title("🌫️ 온도·풍속에 따른 미세먼지(PM10/PM2.5) 계절별 회귀분석")
st.markdown("경남 대기환경정보시스템 등에서 받은 **CSV 또는 Excel 파일**을 업로드해 분석하세요.")

# 1. 파일 업로드
uploaded_file = st.file_uploader("데이터 파일 업로드 (CSV, XLSX)", type=["csv", "xlsx"])

if uploaded_file is not None:
    # 파일 읽기 (인코딩 대응)
    try:
        if uploaded_file.name.endswith('.csv'):
            try:
                df = pd.read_csv(uploaded_file, encoding='cp949')
            except UnicodeDecodeError:
                uploaded_file.seek(0)
                df = pd.read_csv(uploaded_file, encoding='utf-8')
        else:
            df = pd.read_excel(uploaded_file)
    except Exception as e:
        st.error(f"파일을 읽는 중 오류가 발생했습니다: {e}")
        st.stop()

    st.subheader("1. 데이터 미리보기 및 컬럼 매핑")
    st.dataframe(df.head())

    cols = df.columns.tolist()
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        date_col = st.selectbox("날짜/측정일시 컬럼", cols)
    with col2:
        pm_col = st.selectbox("미세먼지(PM10/PM2.5) 컬럼", cols)
    with col3:
        temp_col = st.selectbox("온도(기온) 컬럼", cols)
    with col4:
        wind_col = st.selectbox("풍속 컬럼", cols)

    # 데이터 전처리
    work_df = df[[date_col, pm_col, temp_col, wind_col]].copy()
    work_df[date_col] = pd.to_datetime(work_df[date_col], errors='coerce')
    for c in [pm_col, temp_col, wind_col]:
        work_df[c] = pd.to_numeric(work_df[c], errors='coerce')
    
    work_df = work_df.dropna()
    work_df['월'] = work_df[date_col].dt.month

    # 8~9월과 12~1월 필터링
    df_summer = work_df[work_df['월'].isin([8, 9])]
    df_winter = work_df[work_df['월'].isin([12, 1])]

    st.divider()
    st.subheader("2. 계절별 다중선형회귀분석 결과 (8~9월 vs 12~1월)")

    def run_regression(sub_df, season_name):
        if len(sub_df) < 10:
            st.warning(f"{season_name} 데이터가 부족합니다. (현재 {len(sub_df)}행)")
            return

        X = sub_df[[temp_col, wind_col]]
        X = sm.add_constant(X)  # 상수항 추가
        y = sub_df[pm_col]

        model = sm.OLS(y, X).fit()
        coef_temp = model.params[temp_col]
        coef_wind = model.params[wind_col]
        pval_temp = model.pvalues[temp_col]
        pval_wind = model.pvalues[wind_col]

        st.markdown(f"### 📌 {season_name} (표본 수: {len(sub_df)}개)")
        
        m1, m2, m3 = st.columns(3)
        m1.metric("설명력 (R-squared)", f"{model.rsquared:.3f}")
        m2.metric("온도 회귀계수", f"{coef_temp:.3f}", f"p-value: {pval_temp:.4f}")
        m3.metric("풍속 회귀계수", f"{coef_wind:.3f}", f"p-value: {pval_wind:.4f}")

        # 가설 자동 해석 ("바람이 안 불고 추울수록 높아지는가?")
        temp_msg = "추울수록(온도 ↓) 미세먼지 증가" if coef_temp < 0 else "더울수록(온도 ↑) 미세먼지 증가"
        wind_msg = "바람이 약할수록(풍속 ↓) 미세먼지 증가" if coef_wind < 0 else "바람이 강할수록(풍속 ↑) 미세먼지 증가"
        
        st.info(f"**해석 요약:** {season_name} 데이터에서는 **{temp_msg}**하며, **{wind_msg}**하는 경향을 보입니다. (p-value가 0.05 미만일 때 통계적으로 유의미함)")

        # 산점도 시각화
        fig_col1, fig_col2 = st.columns(2)
        with fig_col1:
            fig1 = px.scatter(sub_df, x=temp_col, y=pm_col, trendline="ols", title=f"{season_name}: 온도 vs 미세먼지")
            st.plotly_chart(fig1, use_container_width=True)
        with fig_col2:
            fig2 = px.scatter(sub_df, x=wind_col, y=pm_col, trendline="ols", title=f"{season_name}: 풍속 vs 미세먼지")
            st.plotly_chart(fig2, use_container_width=True)

        with st.expander(f"{season_name} 상세 통계표(OLS Summary) 보기"):
            st.text(model.summary())

    tab1, tab2 = st.tabs(["☀️ 8~9월 (늦여름/초가을)", "❄️ 12~1월 (한겨울)"])
    with tab1:
        run_regression(df_summer, "8~9월")
    with tab2:
        run_regression(df_winter, "12~1월")

else:
    st.info("👆 위에서 데이터 파일을 업로드하면 분석 결과가 자동으로 생성됩니다.")
