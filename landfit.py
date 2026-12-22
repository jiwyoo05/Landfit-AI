import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import streamlit as st
import folium

from streamlit_folium import st_folium

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.ensemble import RandomForestClassifier

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except Exception:
    XGBOOST_AVAILABLE = False

try:
    import shap
    SHAP_AVAILABLE = True
except Exception:
    SHAP_AVAILABLE = False


# =========================================================
# 1. 기본 설정
# =========================================================

st.set_page_config(
    page_title="Landfit AI - 당진시 유휴부지 활용 추천",
    page_icon="🌱",
    layout="wide"
)

np.random.seed(42)


# =========================================================
# 2. 가상 데이터 생성
# =========================================================

@st.cache_data
def generate_virtual_dangjin_dataset(n=250):
    """
    당진시 기준 가상 필지 데이터셋 생성.
    실제 구현에서는 VWorld, 토지이용계획, 토양정보, 기상정보, 공시지가,
    관광지/도로 접근성 데이터 등을 연결할 수 있음.
    """

    towns = [
        "당진1동", "당진2동", "당진3동",
        "송악읍", "합덕읍",
        "고대면", "석문면", "대호지면", "정미면", "면천면",
        "순성면", "우강면", "신평면", "송산면"
    ]

    land_status = [
        "경작중",
        "유휴농지",
        "저활용공공부지",
        "임야",
        "건축지"
    ]

    zoning = [
        "농림지역",
        "관리지역",
        "도시지역",
        "자연환경보전지역"
    ]

    # 당진시 근처 위경도 대략 범위
    df = pd.DataFrame({
        "parcel_id": [f"DJ-{i:04d}" for i in range(1, n + 1)],
        "town": np.random.choice(towns, n),

        # 지도 표시용 좌표
        "lat": np.random.uniform(36.82, 37.08, n),
        "lon": np.random.uniform(126.45, 126.85, n),

        # 필지 기본 정보
        "area_m2": np.random.randint(500, 30000, n),
        "land_status": np.random.choice(
            land_status,
            n,
            p=[0.35, 0.30, 0.15, 0.10, 0.10]
        ),
        "zoning": np.random.choice(
            zoning,
            n,
            p=[0.35, 0.35, 0.20, 0.10]
        ),
        "agricultural_promotion_area": np.random.choice(
            [0, 1],
            n,
            p=[0.65, 0.35]
        ),
        "public_land": np.random.choice(
            [0, 1],
            n,
            p=[0.75, 0.25]
        ),

        # 환경/물리 조건
        "slope": np.random.uniform(0, 30, n),
        "soil_fertility": np.random.uniform(40, 100, n),
        "soil_drainage": np.random.uniform(40, 100, n),
        "sunlight": np.random.uniform(50, 100, n),
        "flood_risk": np.random.uniform(0, 100, n),
        "water_access": np.random.uniform(30, 100, n),

        # 접근성
        "road_distance_km": np.random.uniform(0.1, 8, n),
        "village_distance_km": np.random.uniform(0.1, 10, n),
        "tourism_distance_km": np.random.uniform(0.1, 20, n),
        "market_distance_km": np.random.uniform(0.1, 15, n),

        # 지역 수요
        "youth_ratio": np.random.uniform(5, 30, n),
        "aging_ratio": np.random.uniform(20, 60, n),

        # 경제성
        "official_land_price": np.random.randint(10000, 250000, n)
    })

    # =====================================================
    # CNN 대체 모듈: 실제 CNN 학습 대신 CNN 출력값을 가상 생성
    # =====================================================
    # 실제 서비스에서는 위성/항공사진을 CNN에 넣어 아래 값들을 산출한다고 가정.
    df["cnn_idle_probability"] = np.random.uniform(0, 1, n)
    df["cultivation_pattern_score"] = np.random.uniform(0, 100, n)
    df["vegetation_irregularity"] = np.random.uniform(0, 100, n)

    # 토지 상태에 따라 CNN 값이 조금 더 현실적으로 보이도록 조정
    idle_mask = df["land_status"].isin(["유휴농지", "저활용공공부지"])
    active_mask = df["land_status"].eq("경작중")

    df.loc[idle_mask, "cnn_idle_probability"] = np.random.uniform(0.60, 0.95, idle_mask.sum())
    df.loc[active_mask, "cnn_idle_probability"] = np.random.uniform(0.05, 0.35, active_mask.sum())

    df.loc[idle_mask, "cultivation_pattern_score"] = np.random.uniform(5, 45, idle_mask.sum())
    df.loc[active_mask, "cultivation_pattern_score"] = np.random.uniform(65, 100, active_mask.sum())

    df.loc[idle_mask, "vegetation_irregularity"] = np.random.uniform(60, 100, idle_mask.sum())
    df.loc[active_mask, "vegetation_irregularity"] = np.random.uniform(10, 45, active_mask.sum())

    return df


# =========================================================
# 3. 규칙 기반 점수화 함수
# =========================================================

def clip_score(series):
    return series.clip(lower=0, upper=100)


def calculate_idle_candidate_score(df):
    """
    CNN 출력값 + 토지 상태를 활용한 유휴부지 후보 점수.
    CNN을 직접 학습하지 않고, CNN 모듈이 산출한 값이라고 가정.
    """

    score = (
        df["cnn_idle_probability"] * 45
        + (100 - df["cultivation_pattern_score"]) * 0.25
        + df["vegetation_irregularity"] * 0.20
    )

    score += np.where(df["land_status"].isin(["유휴농지", "저활용공공부지"]), 15, 0)
    score += np.where(df["land_status"].eq("경작중"), -20, 0)

    return clip_score(score)


def calculate_regulation_risk(row):
    """
    규칙 기반 규제 리스크 판단.
    법적 판단을 AI가 단정하지 않고, 검토 필요성을 알려주는 방식.
    """

    risk = 0

    # 용도지역 기반 리스크
    if row["zoning"] == "자연환경보전지역":
        risk += 40
    elif row["zoning"] == "농림지역":
        risk += 25
    elif row["zoning"] == "관리지역":
        risk += 15
    elif row["zoning"] == "도시지역":
        risk += 10

    # 농업진흥지역이면 농업 외 활용 제한 가능성
    if row["agricultural_promotion_area"] == 1:
        risk += 30

    # 침수 위험
    if row["flood_risk"] >= 70:
        risk += 20
    elif row["flood_risk"] >= 50:
        risk += 10

    # 경사도
    if row["slope"] >= 20:
        risk += 15
    elif row["slope"] >= 12:
        risk += 8

    # 사유지이면 행정 협의 리스크
    if row["public_land"] == 0:
        risk += 5

    return min(risk, 100)


def add_scores(df):
    """
    농업형, 관광체험형, 창업형, 에너지환경형, 공공복지형 점수 계산.
    """

    df = df.copy()

    df["idle_candidate_score"] = calculate_idle_candidate_score(df)
    df["regulation_risk"] = df.apply(calculate_regulation_risk, axis=1)

    # 농업 적합성
    df["agri_score"] = (
        df["soil_fertility"] * 0.25
        + df["soil_drainage"] * 0.20
        + df["sunlight"] * 0.15
        + df["water_access"] * 0.15
        + (100 - df["slope"] * 3) * 0.15
        + (100 - df["flood_risk"]) * 0.10
    )
    df["agri_score"] += np.where(df["agricultural_promotion_area"] == 1, 8, 0)
    df["agri_score"] = clip_score(df["agri_score"])

    # 관광체험형 적합성
    df["tourism_score"] = (
        (100 - df["tourism_distance_km"] * 4) * 0.30
        + (100 - df["road_distance_km"] * 8) * 0.25
        + (100 - df["village_distance_km"] * 5) * 0.20
        + (df["area_m2"] / 30000 * 100) * 0.15
        + df["idle_candidate_score"] * 0.10
    )
    df["tourism_score"] -= df["regulation_risk"] * 0.20
    df["tourism_score"] = clip_score(df["tourism_score"])

    # 창업형 적합성
    df["startup_score"] = (
        (100 - df["market_distance_km"] * 5) * 0.35
        + (100 - df["road_distance_km"] * 8) * 0.25
        + df["youth_ratio"] * 1.20
        + df["public_land"] * 12
        + df["idle_candidate_score"] * 0.10
    )
    df["startup_score"] -= df["regulation_risk"] * 0.25
    df["startup_score"] = clip_score(df["startup_score"])

    # 에너지환경형 적합성
    df["energy_score"] = (
        df["sunlight"] * 0.35
        + (df["area_m2"] / 30000 * 100) * 0.25
        + (100 - df["slope"] * 3) * 0.20
        + df["idle_candidate_score"] * 0.10
        + (100 - df["village_distance_km"] * 5) * 0.10
    )
    df["energy_score"] -= df["regulation_risk"] * 0.15
    df["energy_score"] = clip_score(df["energy_score"])

    # 공공복지형 적합성
    df["welfare_score"] = (
        df["aging_ratio"] * 0.50
        + (100 - df["village_distance_km"] * 8) * 0.25
        + df["public_land"] * 15
        + (100 - df["road_distance_km"] * 8) * 0.10
        + df["idle_candidate_score"] * 0.10
    )
    df["welfare_score"] -= df["regulation_risk"] * 0.10
    df["welfare_score"] = clip_score(df["welfare_score"])

    # 경제성 점수
    # 공시지가가 너무 높으면 사업비 부담이 크다고 가정.
    df["economic_score"] = (
        (100 - (df["official_land_price"] / df["official_land_price"].max() * 100)) * 0.45
        + (df["area_m2"] / 30000 * 100) * 0.25
        + (100 - df["road_distance_km"] * 8) * 0.20
        + df["public_land"] * 10
    )
    df["economic_score"] = clip_score(df["economic_score"])

    return df


# =========================================================
# 4. 추천 라벨 생성
# =========================================================

def make_recommendation_label(row):
    """
    규칙 기반 추천 라벨 생성.
    이후 XGBoost/RandomForest의 학습 정답 y로 사용.
    """

    # 규제 리스크가 너무 높으면 개발성 사업보다 보전형 권고
    if row["regulation_risk"] >= 78:
        return "보전형"

    # CNN 기반 유휴부지 후보 점수가 낮고 현재 경작 중이면 굳이 전환하지 않음
    if row["idle_candidate_score"] < 35 and row["land_status"] == "경작중":
        return "기존농업유지"

    # 농업진흥지역은 농업형 우선
    if row["agricultural_promotion_area"] == 1 and row["agri_score"] >= 60:
        return "농업형"

    scores = {
        "농업형": row["agri_score"],
        "관광체험형": row["tourism_score"],
        "창업형": row["startup_score"],
        "에너지환경형": row["energy_score"],
        "공공복지형": row["welfare_score"]
    }

    return max(scores, key=scores.get)


def add_recommendation(df):
    df = df.copy()
    df["recommended_type"] = df.apply(make_recommendation_label, axis=1)

    # 종합 우선순위 점수
    df["priority_score"] = (
        df["idle_candidate_score"] * 0.25
        + df[["agri_score", "tourism_score", "startup_score", "energy_score", "welfare_score"]].max(axis=1) * 0.35
        + df["economic_score"] * 0.20
        + (100 - df["regulation_risk"]) * 0.20
    )
    df["priority_score"] = clip_score(df["priority_score"])

    return df


# =========================================================
# 5. 간단 RAG 흉내: 규제 설명 검색
# =========================================================

REGULATION_DOCS = [
    {
        "title": "농업진흥지역 관련 검토",
        "keywords": ["농업진흥지역", "농림지역", "농업형"],
        "content": "농업진흥지역은 농업 생산과 농지 보전을 우선하는 지역이므로 일반 상업시설이나 비농업 시설 설치에는 제한이 있을 수 있습니다. 따라서 청년농업, 스마트팜, 특화작물 재배 등 농업과 직접 연결되는 활용안이 상대적으로 적합합니다."
    },
    {
        "title": "자연환경보전지역 관련 검토",
        "keywords": ["자연환경보전지역", "보전형", "환경"],
        "content": "자연환경보전지역은 환경 보전 목적이 강하므로 개발형 사업보다는 생태 보전, 경관 관리, 저강도 체험 프로그램 등 보전 중심 활용이 우선되어야 합니다."
    },
    {
        "title": "침수 위험 검토",
        "keywords": ["침수", "flood", "위험"],
        "content": "침수 위험이 높은 부지는 건축물 설치나 상시 운영 시설 조성에 주의가 필요합니다. 배수 계획, 재해 위험 검토, 현장 조사가 선행되어야 합니다."
    },
    {
        "title": "공공부지 활용 검토",
        "keywords": ["공공부지", "복지", "창업"],
        "content": "공공부지는 사유지보다 행정적 활용 가능성이 높을 수 있으나, 주민 의견 수렴과 사업 목적의 공공성 검토가 필요합니다."
    },
    {
        "title": "농촌 관광체험형 사업 검토",
        "keywords": ["관광", "체험", "마을"],
        "content": "관광지, 도로, 마을 접근성이 좋은 부지는 농촌 체험장, 로컬푸드 체험 공간, 지역 문화 연계 프로그램으로 활용 가능성이 있습니다."
    }
]


def simple_rag_search(row):
    """
    실제 RAG는 벡터DB + 임베딩 + LLM으로 구현하지만,
    여기서는 기획 발표용으로 키워드 검색 기반 설명을 생성.
    """

    query_keywords = []

    query_keywords.append(row["zoning"])
    query_keywords.append(row["recommended_type"])

    if row["agricultural_promotion_area"] == 1:
        query_keywords.append("농업진흥지역")

    if row["flood_risk"] >= 70:
        query_keywords.append("침수")

    if row["public_land"] == 1:
        query_keywords.append("공공부지")

    matched_docs = []

    for doc in REGULATION_DOCS:
        for keyword in doc["keywords"]:
            if keyword in query_keywords:
                matched_docs.append(doc)
                break

    if not matched_docs:
        return "해당 부지는 기본적인 행정 검토가 필요합니다. AI 추천 결과는 최종 인허가 판단이 아니며, 담당 부서와 전문가 검토가 필요합니다."

    explanation = ""
    for doc in matched_docs[:2]:
        explanation += f"[{doc['title']}] {doc['content']} "

    explanation += "AI 추천 결과는 참고용이며, 최종 판단은 지자체 담당 부서와 전문가 검토가 필요합니다."

    return explanation


# =========================================================
# 6. 모델 학습
# =========================================================

FEATURES = [
    "area_m2",
    "agricultural_promotion_area",
    "public_land",
    "slope",
    "soil_fertility",
    "soil_drainage",
    "sunlight",
    "flood_risk",
    "water_access",
    "road_distance_km",
    "village_distance_km",
    "tourism_distance_km",
    "market_distance_km",
    "youth_ratio",
    "aging_ratio",
    "official_land_price",
    "cnn_idle_probability",
    "cultivation_pattern_score",
    "vegetation_irregularity",
    "idle_candidate_score",
    "regulation_risk",
    "agri_score",
    "tourism_score",
    "startup_score",
    "energy_score",
    "welfare_score",
    "economic_score"
]


@st.cache_resource
def train_models(df):
    """
    RandomForest와 XGBoost를 모두 학습.
    XGBoost 설치가 안 되어 있으면 RandomForest만 사용.
    """

    X = df[FEATURES]
    y = df["recommended_type"]

    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_encoded,
        test_size=0.2,
        random_state=42,
        stratify=y_encoded
    )

    rf_model = RandomForestClassifier(
        n_estimators=250,
        max_depth=8,
        random_state=42,
        class_weight="balanced"
    )
    rf_model.fit(X_train, y_train)

    rf_pred = rf_model.predict(X_test)
    rf_result = {
        "accuracy": accuracy_score(y_test, rf_pred),
        "f1_macro": f1_score(y_test, rf_pred, average="macro"),
        "report": classification_report(
            y_test,
            rf_pred,
            target_names=encoder.classes_,
            output_dict=False
        )
    }

    xgb_model = None
    xgb_result = None

    if XGBOOST_AVAILABLE:
        xgb_model = XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.08,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="multi:softprob",
            eval_metric="mlogloss",
            random_state=42
        )
        xgb_model.fit(X_train, y_train)

        xgb_pred = xgb_model.predict(X_test)
        xgb_result = {
            "accuracy": accuracy_score(y_test, xgb_pred),
            "f1_macro": f1_score(y_test, xgb_pred, average="macro"),
            "report": classification_report(
                y_test,
                xgb_pred,
                target_names=encoder.classes_,
                output_dict=False
            )
        }

    return {
        "encoder": encoder,
        "X_train": X_train,
        "X_test": X_test,
        "y_test": y_test,
        "rf_model": rf_model,
        "rf_result": rf_result,
        "xgb_model": xgb_model,
        "xgb_result": xgb_result
    }


def predict_with_model(model, encoder, df):
    X = df[FEATURES]
    pred_encoded = model.predict(X)
    pred_label = encoder.inverse_transform(pred_encoded)
    return pred_label


# =========================================================
# 7. 추천 이유 생성
# =========================================================

def generate_reason(row):
    reasons = []

    if row["idle_candidate_score"] >= 70:
        reasons.append("CNN 기반 유휴부지 후보 점수가 높음")
    elif row["idle_candidate_score"] <= 35:
        reasons.append("현재 활용도가 낮다고 보기 어려움")

    if row["agri_score"] >= 70:
        reasons.append("토양·배수·일조 조건이 농업 활용에 적합")

    if row["tourism_score"] >= 70:
        reasons.append("관광지·도로·마을 접근성이 좋아 체험형 사업 가능성 높음")

    if row["startup_score"] >= 70:
        reasons.append("상권·도로 접근성과 청년 인구 조건이 창업형 활용에 유리")

    if row["energy_score"] >= 70:
        reasons.append("일조량과 면적 조건이 에너지환경형 활용에 유리")

    if row["welfare_score"] >= 70:
        reasons.append("마을 접근성과 고령화 수요를 고려할 때 공공복지형 활용 가능성 있음")

    if row["regulation_risk"] >= 70:
        reasons.append("규제 리스크가 높아 개발형 사업은 신중한 검토 필요")
    elif row["regulation_risk"] <= 35:
        reasons.append("규제 리스크가 상대적으로 낮음")

    if row["public_land"] == 1:
        reasons.append("공공부지로 가정되어 행정적 활용 가능성이 상대적으로 높음")

    if not reasons:
        reasons.append("복합 조건상 추가 현장 조사가 필요함")

    return " · ".join(reasons)


# =========================================================
# 8. 색상 설정
# =========================================================

TYPE_COLORS = {
    "농업형": "green",
    "관광체험형": "blue",
    "창업형": "purple",
    "에너지환경형": "orange",
    "공공복지형": "pink",
    "보전형": "darkgreen",
    "기존농업유지": "gray"
}


# =========================================================
# 9. 데이터 준비
# =========================================================

df_raw = generate_virtual_dangjin_dataset(n=300)
df = add_scores(df_raw)
df = add_recommendation(df)

model_pack = train_models(df)

encoder = model_pack["encoder"]
rf_model = model_pack["rf_model"]
xgb_model = model_pack["xgb_model"]

# XGBoost가 가능하면 XGBoost를 기본 모델로 사용
if xgb_model is not None:
    main_model = xgb_model
    main_model_name = "XGBoost"
else:
    main_model = rf_model
    main_model_name = "Random Forest"

df["ml_predicted_type"] = predict_with_model(main_model, encoder, df)
df["recommend_reason"] = df.apply(generate_reason, axis=1)
df["rag_explanation"] = df.apply(simple_rag_search, axis=1)


# =========================================================
# 10. 화면 구성
# =========================================================

st.title("🌱 Landfit AI")
st.subheader("충남 당진시 유휴농지·저활용 부지 활용 전략 추천 시스템")

st.markdown(
    """
    이 프로토타입은 당진시 기준의 **가상 필지 데이터셋**을 사용합니다.  
    실제 CNN 학습 대신, 위성·항공사진 분석 결과를 가정한 `CNN 유휴지 확률` 변수를 생성했고,  
    XGBoost/RandomForest, 규칙 기반 규제 판단, 간단 RAG 설명, 지도 시각화를 결합했습니다.
    """
)


# =========================================================
# 11. 사이드바 필터
# =========================================================

st.sidebar.header("필터 설정")

selected_town = st.sidebar.selectbox(
    "읍면동 선택",
    ["전체"] + sorted(df["town"].unique().tolist())
)

selected_type = st.sidebar.selectbox(
    "추천 유형 선택",
    ["전체"] + sorted(df["recommended_type"].unique().tolist())
)

risk_range = st.sidebar.slider(
    "규제 리스크 범위",
    0,
    100,
    (0, 100)
)

priority_min = st.sidebar.slider(
    "최소 우선순위 점수",
    0,
    100,
    0
)

idle_min = st.sidebar.slider(
    "최소 유휴부지 후보 점수",
    0,
    100,
    0
)

filtered = df.copy()

if selected_town != "전체":
    filtered = filtered[filtered["town"] == selected_town]

if selected_type != "전체":
    filtered = filtered[filtered["recommended_type"] == selected_type]

filtered = filtered[
    (filtered["regulation_risk"] >= risk_range[0])
    & (filtered["regulation_risk"] <= risk_range[1])
    & (filtered["priority_score"] >= priority_min)
    & (filtered["idle_candidate_score"] >= idle_min)
]


# =========================================================
# 12. 핵심 지표 카드
# =========================================================

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("전체 필지 수", f"{len(df):,}개")

with col2:
    st.metric("필터 적용 필지 수", f"{len(filtered):,}개")

with col3:
    st.metric("평균 우선순위 점수", f"{filtered['priority_score'].mean():.1f}" if len(filtered) > 0 else "-")

with col4:
    st.metric("사용 모델", main_model_name)


# =========================================================
# 13. 탭 구성
# =========================================================

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🗺️ 지도 대시보드",
    "📊 데이터 테이블",
    "🤖 모델 성능",
    "🔍 추천 근거",
    "📘 구현 구조"
])


# =========================================================
# TAB 1. 지도 대시보드
# =========================================================

with tab1:
    st.subheader("당진시 유휴부지 후보 지도")

    if len(filtered) == 0:
        st.warning("조건에 맞는 필지가 없습니다. 필터를 조정해 주세요.")
    else:
        m = folium.Map(
            location=[36.92, 126.65],
            zoom_start=11,
            tiles="OpenStreetMap"
        )

        for _, row in filtered.iterrows():
            color = TYPE_COLORS.get(row["recommended_type"], "blue")

            popup_html = f"""
            <div style="width: 320px">
                <h4>{row['parcel_id']}</h4>
                <b>지역:</b> {row['town']}<br>
                <b>현재 상태:</b> {row['land_status']}<br>
                <b>면적:</b> {row['area_m2']:,}㎡<br>
                <b>용도지역:</b> {row['zoning']}<br>
                <b>농업진흥지역:</b> {'예' if row['agricultural_promotion_area'] == 1 else '아니오'}<br>
                <hr>
                <b>규칙 기반 추천:</b> {row['recommended_type']}<br>
                <b>ML 예측 추천:</b> {row['ml_predicted_type']}<br>
                <b>우선순위 점수:</b> {row['priority_score']:.1f}<br>
                <b>유휴부지 후보 점수:</b> {row['idle_candidate_score']:.1f}<br>
                <b>규제 리스크:</b> {row['regulation_risk']:.1f}<br>
                <hr>
                <b>추천 이유:</b><br>
                {row['recommend_reason']}
            </div>
            """

            folium.CircleMarker(
                location=[row["lat"], row["lon"]],
                radius=7,
                popup=folium.Popup(popup_html, max_width=360),
                tooltip=f"{row['parcel_id']} - {row['recommended_type']}",
                color=color,
                fill=True,
                fill_color=color,
                fill_opacity=0.75
            ).add_to(m)

        st_folium(m, width=1200, height=620)

        st.caption(
            "색상은 추천 활용 유형을 의미합니다. 지도 위 마커를 클릭하면 필지별 상세 정보와 추천 이유를 확인할 수 있습니다."
        )


# =========================================================
# TAB 2. 데이터 테이블
# =========================================================

with tab2:
    st.subheader("필지별 분석 결과")

    show_cols = [
        "parcel_id",
        "town",
        "land_status",
        "area_m2",
        "zoning",
        "agricultural_promotion_area",
        "public_land",
        "cnn_idle_probability",
        "idle_candidate_score",
        "regulation_risk",
        "agri_score",
        "tourism_score",
        "startup_score",
        "energy_score",
        "welfare_score",
        "economic_score",
        "priority_score",
        "recommended_type",
        "ml_predicted_type"
    ]

    st.dataframe(
        filtered[show_cols].sort_values("priority_score", ascending=False),
        use_container_width=True
    )

    csv = filtered[show_cols].to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        "CSV 다운로드",
        data=csv,
        file_name="dangjin_landfit_result.csv",
        mime="text/csv"
    )


# =========================================================
# TAB 3. 모델 성능
# =========================================================

with tab3:
    st.subheader("추천 모델 성능")

    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("### Random Forest")
        st.metric("Accuracy", f"{model_pack['rf_result']['accuracy']:.3f}")
        st.metric("Macro F1", f"{model_pack['rf_result']['f1_macro']:.3f}")
        with st.expander("분류 리포트 보기"):
            st.text(model_pack["rf_result"]["report"])

    with col_b:
        st.markdown("### XGBoost")
        if model_pack["xgb_result"] is not None:
            st.metric("Accuracy", f"{model_pack['xgb_result']['accuracy']:.3f}")
            st.metric("Macro F1", f"{model_pack['xgb_result']['f1_macro']:.3f}")
            with st.expander("분류 리포트 보기"):
                st.text(model_pack["xgb_result"]["report"])
        else:
            st.warning("XGBoost가 설치되어 있지 않아 Random Forest만 실행되었습니다.")

    st.markdown("### Feature Importance")

    if hasattr(main_model, "feature_importances_"):
        importance_df = pd.DataFrame({
            "feature": FEATURES,
            "importance": main_model.feature_importances_
        }).sort_values("importance", ascending=False)

        st.bar_chart(
            importance_df.set_index("feature").head(15)
        )

        st.dataframe(
            importance_df,
            use_container_width=True
        )


# =========================================================
# TAB 4. 추천 근거
# =========================================================

with tab4:
    st.subheader("필지별 추천 근거와 규제 설명")

    if len(filtered) == 0:
        st.warning("조건에 맞는 필지가 없습니다.")
    else:
        selected_parcel = st.selectbox(
            "필지 선택",
            filtered.sort_values("priority_score", ascending=False)["parcel_id"].tolist()
        )

        row = filtered[filtered["parcel_id"] == selected_parcel].iloc[0]

        c1, c2, c3 = st.columns(3)

        with c1:
            st.metric("추천 활용 유형", row["recommended_type"])
            st.metric("ML 예측 유형", row["ml_predicted_type"])

        with c2:
            st.metric("우선순위 점수", f"{row['priority_score']:.1f}")
            st.metric("유휴부지 후보 점수", f"{row['idle_candidate_score']:.1f}")

        with c3:
            st.metric("규제 리스크", f"{row['regulation_risk']:.1f}")
            st.metric("경제성 점수", f"{row['economic_score']:.1f}")

        st.markdown("### 점수 상세")

        score_detail = pd.DataFrame({
            "항목": [
                "농업 적합성",
                "관광체험 적합성",
                "창업 적합성",
                "에너지환경 적합성",
                "공공복지 적합성",
                "경제성",
                "규제 리스크",
                "유휴부지 후보"
            ],
            "점수": [
                row["agri_score"],
                row["tourism_score"],
                row["startup_score"],
                row["energy_score"],
                row["welfare_score"],
                row["economic_score"],
                row["regulation_risk"],
                row["idle_candidate_score"]
            ]
        })

        st.bar_chart(score_detail.set_index("항목"))

        st.markdown("### 추천 이유")
        st.info(row["recommend_reason"])

        st.markdown("### 규제 설명")
        st.warning(row["rag_explanation"])

        st.markdown("### CNN 대체 변수")
        st.write(
            {
                "CNN 유휴농지 확률": round(row["cnn_idle_probability"], 3),
                "경작 패턴 점수": round(row["cultivation_pattern_score"], 1),
                "식생 불규칙성": round(row["vegetation_irregularity"], 1)
            }
        )

        # SHAP은 환경에 따라 무거울 수 있으므로 선택적으로 사용
        if SHAP_AVAILABLE and st.checkbox("SHAP 설명 시도하기"):
            try:
                st.markdown("### SHAP 기반 설명")
                X_sample = df[FEATURES].sample(min(100, len(df)), random_state=42)

                explainer = shap.TreeExplainer(main_model)
                shap_values = explainer.shap_values(X_sample)

                st.write(
                    "SHAP은 모델 예측에 각 변수가 어떤 영향을 주었는지 설명하는 방법입니다. "
                    "현재 화면에서는 환경 호환성 문제를 피하기 위해 Feature Importance를 기본 설명으로 사용합니다."
                )

                importance_df = pd.DataFrame({
                    "feature": FEATURES,
                    "importance": main_model.feature_importances_
                }).sort_values("importance", ascending=False)

                st.dataframe(importance_df.head(10), use_container_width=True)

            except Exception as e:
                st.error(f"SHAP 계산 중 오류가 발생했습니다: {e}")


# =========================================================
# TAB 5. 구현 구조
# =========================================================

with tab5:
    st.subheader("Landfit AI 구현 구조")

    st.markdown(
        """
        ### 1. CNN 기반 유휴부지 탐지 모듈
        
        실제 CNN을 학습하지는 않았지만, 위성·항공사진 분석 결과를 가정한 변수를 생성했습니다.
        
        - `cnn_idle_probability`: 유휴농지일 확률
        - `cultivation_pattern_score`: 경작 패턴이 얼마나 뚜렷한지
        - `vegetation_irregularity`: 식생이 얼마나 불규칙한지
        - `idle_candidate_score`: 위 값을 종합한 유휴부지 후보 점수
        
        실제 서비스에서는 이 부분을 ResNet, EfficientNet, MobileNet 등 CNN 모델로 대체할 수 있습니다.
        
        ---
        
        ### 2. 규칙 기반 규제 리스크 판단
        
        규제 판단은 AI가 단정하면 위험하므로, 규칙 기반으로 처리했습니다.
        
        - 농업진흥지역이면 농업 외 활용 제한 가능성 증가
        - 자연환경보전지역이면 보전형 활용 우선
        - 침수 위험과 경사도가 높으면 사업 리스크 증가
        - 공공부지 여부에 따라 행정 활용 가능성 차등 반영
        
        ---
        
        ### 3. XGBoost / Random Forest 추천 모델
        
        입력 변수:
        
        - 토양 비옥도
        - 배수성
        - 일조량
        - 경사도
        - 침수 위험
        - 도로·마을·관광지·상권 거리
        - 청년 인구 비율
        - 고령화율
        - 공시지가
        - CNN 대체 변수
        - 규제 리스크
        - 각 활용 유형별 점수
        
        출력값:
        
        - 농업형
        - 관광체험형
        - 창업형
        - 에너지환경형
        - 공공복지형
        - 보전형
        - 기존농업유지
        
        ---
        
        ### 4. 간단 RAG 설명 모듈
        
        실제 RAG는 법령·조례 문서를 벡터DB에 저장한 뒤 검색하고, LLM이 근거 기반 답변을 생성하는 방식입니다.
        이 프로토타입에서는 키워드 기반 문서 검색으로 규제 설명을 흉내 냈습니다.
        
        ---
        
        ### 5. GIS 지도 대시보드
        
        Folium을 사용해 당진시 가상 필지를 지도에 표시했습니다.
        필지를 클릭하면 추천 유형, 우선순위 점수, 규제 리스크, 추천 이유를 확인할 수 있습니다.
        """
    )