"""PECVD FDC / VM. app13.py에서 실행하고 학습용 CSV를 업로드합니다."""

from pathlib import Path
import hashlib, json, io, uuid
from datetime import datetime
import os
import tempfile
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import altair as alt
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.linear_model import (
    LogisticRegression,
    LinearRegression,
    Ridge,
    Lasso,
    ElasticNet,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from xgboost import XGBClassifier, XGBRegressor
from lightgbm import LGBMClassifier, LGBMRegressor

ROOT = Path(__file__).resolve().parent
TH, PC = "Depo_THK", "Particle"
KEY = ["LOT", "WF", "TKIN time"]
CAT = ["Chamber", "Precursor"]
NUM = [
    "SiO2 Under SiN depo THK",
    "SiO2 Under SiN CMP THK",
    "etch RF reflect power",
    "ashing time",
    "pre clean chemical flow rate",
    "Chuck center temp",
    "Chamber pressure",
    "Precursor flow rate",
    "RF Power",
    "RF reflect Power Max",
    "Main process time",
    "PRE PC",
    "PRE THK AVG",
]
FEATURES = NUM + CAT
POST = ["POST THK AVG", "POST PC"]

A, B, BOTH = TH + "_y", PC + "_y", "Combined_y"
LABELS = {
    A: "두께 불량",
    B: "Particle 불량",
    BOTH: "종합 불량",
    TH: "추가 증착량",
    PC: "Particle 증가량",
}
CLASSES = [A, B, BOTH]
HISTORY = ROOT / "model9"
EDGE = "Chuck Edge temp"


def check(df, cols):
    missing = [c for c in cols if c not in df]
    if missing:
        raise ValueError("필수 열 누락 • " + ", ".join(missing))
    for c in cols:
        if c in NUM + POST + [EDGE]:
            df[c] = pd.to_numeric(df[c], errors="coerce")
            if not np.isfinite(df[c]).all():
                raise ValueError(f"{c} 열의 결측치 또는 숫자 형식을 확인하세요.")
        elif df[c].isna().any() or df[c].astype(str).str.strip().eq("").any():
            raise ValueError(f"{c} 열에 빈 값이 있습니다.")


MODES = ["무작위", "LOT별", "시간순"]


def method(cfg):
    return cfg.get("split", MODES[0])


def split_data(df, train_pct, mode="무작위"):
    if mode not in MODES:
        raise ValueError("분할 방식을 확인하세요.")
    if mode != MODES[0]:
        key = "LOT" if mode == "LOT별" else "TKIN time"
        check(df, [key])
        if key == "LOT":
            group = df[key].astype(str).str.strip()
            units = np.random.default_rng(42).permutation(sorted(group.unique()))
        else:
            group = pd.to_numeric(df[key], errors="coerce")
            if group.isna().all():
                group = pd.to_datetime(df[key], errors="coerce", format="mixed", utc=True)
            if group.isna().any() or (pd.api.types.is_numeric_dtype(group) and not np.isfinite(group).all()):
                raise ValueError("TKIN time을 숫자 또는 일관된 날짜·시간 형식으로 입력하세요.")
            units = group.drop_duplicates().sort_values().tolist()
        if len(units) < 3:
            raise ValueError(f"{key}에 서로 다른 값이 3개 이상 필요합니다.")
        sizes = group.value_counts().reindex(units).cumsum().to_numpy()
        # 묶음을 자르지 않고 각 구간에 최소 두 행을 확보한다.
        ends = np.flatnonzero(sizes <= len(df) - 2)
        starts = np.flatnonzero((sizes >= 2) & (sizes <= (sizes[ends[-1]] - 2 if ends.size else 0)))
        if not starts.size:
            raise ValueError("묶음을 유지하면서 각 구간에 2행 이상 배정할 수 없습니다.")
        i = min(starts, key=lambda x: abs(sizes[x] - len(df)*train_pct/100))
        j = min(ends[sizes[ends] >= sizes[i]+2], key=lambda x: abs(2*sizes[x]-len(df)-sizes[i]))
        order = group.map({v: n for n, v in enumerate(units)}).to_numpy().argsort(kind="stable")
        ordered = df.iloc[order]
        return tuple(ordered.iloc[a:b].copy() for a,b in
                     [(0,sizes[i]), (sizes[i],sizes[j]), (sizes[j],len(df))])

    # 검사 대상 모두 동일하게 배정. 남은 데이터는 검증과 시험에 절반씩 사용.
    train, rest = train_test_split(df, train_size=train_pct / 100, random_state=42)
    valid, test = train_test_split(rest, test_size=0.5, random_state=42)
    return train.copy(), valid.copy(), test.copy()


def classifiers(ratio):
    # KNN은 class_weight를 지원하지 않아 원본의 기본 투표 방식 유지
    return {
        "LogisticRegression": LogisticRegression(
            max_iter=1000, C=0.5, class_weight={0: 1, 1: ratio}, random_state=42
        ),
        "KNN": KNeighborsClassifier(),
        "RandomForestClassifier": RandomForestClassifier(
            n_estimators=100, class_weight={0: 1, 1: ratio}, random_state=42
        ),
        "XGBoost": XGBClassifier(
            scale_pos_weight=ratio, eval_metric="logloss", random_state=42
        ),
        "LightGBM": LGBMClassifier(
            class_weight={0: 1, 1: ratio},
            random_state=42,
            verbosity=-1,
            n_estimators=100,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=10,
            importance_type="gain",
        ),
    }


def regressors():
    return {
        "LinearRegression": LinearRegression(),
        "Ridge(L2)": Ridge(alpha=10.0),
        "Lasso(L1)": Lasso(alpha=1.0),
        "ElasticNet": ElasticNet(alpha=1.0, l1_ratio=0.5),
        "RandomForestRegressor": RandomForestRegressor(
            n_estimators=100, max_depth=6, min_samples_leaf=5, random_state=42
        ),
        "XGBoost": XGBRegressor(
            n_estimators=100, learning_rate=0.05, max_depth=4, random_state=42
        ),
        "LightGBM": LGBMRegressor(
            n_estimators=100,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=10,
            verbosity=-1,
            random_state=42,
        ),
    }


def metrics(y, pred, regression, particle=False):
    if regression:
        unit = "" if particle else " (Å)"
        return {
            "R²": r2_score(y, pred),
            "MAE" + unit: mean_absolute_error(y, pred),
            "RMSE" + unit: np.sqrt(mean_squared_error(y, pred)),
            "최대 절대 오차" + unit: np.max(np.abs(np.asarray(y) - pred)),
        }
    return {
        "Accuracy": accuracy_score(y, pred),
        "Precision": precision_score(y, pred, zero_division=0),
        "Recall": recall_score(y, pred, zero_division=0),
        "F1": f1_score(y, pred, zero_division=0),
    }


def variants(name, optimize):
    yield {}
    if not optimize:
        return
    grid = {
        "KNN": ("n_neighbors", [3, 9]),
        "LogisticRegression": ("C", [0.1, 2.0]),
        "RandomForestClassifier": ("max_depth", [6, 12]),
        "RandomForestRegressor": ("max_depth", [4, 12]),
        "XGBoost": ("max_depth", [3, 8]),
        "LightGBM": ("num_leaves", [7, 31]),
        "Ridge(L2)": ("alpha", [0.1, 1.0]),
        "Lasso(L1)": ("alpha", [0.01, 0.1]),
        "ElasticNet": ("alpha", [0.01, 0.1]),
        "LinearRegression": ("fit_intercept", [False]),
    }
    key, values = grid[name]
    for value in values:
        yield {key: value}


def fit_models(
    parts,
    target,
    criterion,
    min_recall,
    features,
    candidates,
    scale,
    weighted,
    optimize=False,
):
    train, valid, test = parts
    reg = target in (TH, PC)
    nums = [k for k in features if k not in CAT]
    cats = [k for k in features if k in CAT]
    ratio = None
    if reg:
        models = regressors()
    else:
        if any(d[target].nunique() < 2 for d in (train, valid)):
            raise ValueError(
                "학습 또는 검증에 양품과 불량이 모두 필요합니다. 판정 기준과 분할 비율을 확인하세요."
            )
        ratio = float((train[target] == 0).sum() / (train[target] == 1).sum())
        ratio = (
            ratio if weighted == "auto" or weighted is True else float(weighted or 1.0)
        )
        models = classifiers(ratio)
    rows, fitted = [], {}
    for name, estimator in models.items():
        if name not in candidates:
            continue
        if isinstance(
            estimator, (LGBMClassifier, LGBMRegressor, XGBClassifier, XGBRegressor)
        ):
            estimator.set_params(n_jobs=2)
        prep = ColumnTransformer(
            [
                ("num", StandardScaler() if scale else "passthrough", nums),
                (
                    "cat",
                    OneHotEncoder(
                        drop="first", handle_unknown="error", sparse_output=False
                    ),
                    cats,
                ),
            ]
        )
        for params in variants(name, optimize):
            setting = ", ".join(f"{k}={v}" for k, v in params.items()) or "기본"
            pipe = make_pipeline(clone(prep), clone(estimator).set_params(**params))
            pipe.fit(train[features], train[target])
            pred = pipe.predict(valid[features])
            rows.append(
                {
                    "모델": name,
                    "설정": setting,
                    **metrics(valid[target], pred, reg, target == PC),
                }
            )
            fitted[(name, setting)] = pipe
    scores = pd.DataFrame(rows).sort_values(
        criterion, ascending=criterion.startswith(("MAE", "RMSE")), kind="stable"
    )
    eligible = scores if reg else scores[scores.Recall >= min_recall]
    if eligible.empty:
        return scores, None
    name = eligible.iloc[0]["모델"]
    setting = eligible.iloc[0]["설정"]
    best = fitted[(name, setting)]
    imp = permutation_importance(
        best,
        valid[features],
        valid[target],
        n_repeats=3,
        scoring="r2" if reg else "f1",
        random_state=42,
    )
    return scores, dict(
        model=best,
        setting=setting,
        winning_index=eligible.index[0],
        name=name,
        target=target,
        features=features,
        ratio=ratio,
        importance=imp.importances_mean,
        scores=scores,
        criterion=criterion,
        min_recall=min_recall,
    )


def predict(bundle, df):
    features = bundle["features"]
    check(df, features)
    for c, allowed in bundle["allowed"].items():
        if not df[c].isin(allowed).all():
            raise ValueError(
                f"{c}에 학습하지 않은 범주가 있습니다. 허용값 {list(allowed)}"
            )
    return bundle["model"].predict(df[features])


def groups(df):
    if not set(
        [
            "Chuck center temp",
            "Chamber pressure",
            "Precursor flow rate",
            "RF Power",
            "Main process time",
            "Precursor",
            A,
            B,
        ]
    ).issubset(df):
        return None
    base = (
        df["Chuck center temp"].eq(120)
        & df["Chamber pressure"].eq(1200)
        & df["Precursor flow rate"].eq(50)
        & df["RF Power"].eq(300)
        & df["Main process time"].eq(np.where(df.Precursor.eq("SiH4"), 120, 60))
    )
    return np.select(
        [~base, df[TH + "_y"].eq(1) | df[PC + "_y"].eq(1)],
        ["Split 추정", "기준 조건 · 이상"],
        default="기준 조건 · 정상",
    )


def histogram(values, limits, title):
    counts, edges = np.histogram(values, bins=55)
    frame = pd.DataFrame({"start": edges[:-1], "end": edges[1:], "count": counts})
    bars = (
        alt.Chart(frame)
        .mark_bar(color="#167b80")
        .encode(
            x=alt.X("start:Q", title=title, scale=alt.Scale(zero=False)),
            x2="end:Q",
            y=alt.Y("count:Q", title="웨이퍼 수"),
            tooltip=["start:Q", "end:Q", "count:Q"],
        )
    )
    rules = (
        alt.Chart(pd.DataFrame({"limit": limits}))
        .mark_rule(color="#d65131", strokeWidth=2)
        .encode(x="limit:Q", tooltip=["limit:Q"])
    )
    st.altair_chart((bars + rules).properties(height=170), width="stretch")


def detail(m):
    scores = m["scores"].copy()
    scores.insert(
        0,
        "선정",
        np.where(
            scores.index
            == m.get("winning_index", scores.index[scores["모델"] == m["name"]][0]),
            "✓",
            "",
        ),
    )
    st.caption("후보별 검증 점수 · ✓ 최종 선정")
    st.dataframe(scores.round(5), hide_index=True, width="stretch")
    if "설정" in scores:
        scores["모델"] += " · " + scores["설정"]
    st.bar_chart(
        scores.set_index("모델")[m["criterion"]],
        horizontal=True,
        height=220,
        color="#167b80",
    )
    if m["target"] in CLASSES:
        st.caption("시험 데이터 혼동행렬")
        st.dataframe(
            pd.DataFrame(
                confusion_matrix(m["actual"], m["predicted"], labels=[0, 1]),
                index=["실제 양품", "실제 불량"],
                columns=["예측 양품", "예측 불량"],
            ),
            width="stretch",
        )
    imp = pd.DataFrame({"공정 인자": m["features"], "점수 감소": m["importance"]})
    st.caption(
        "변수 중요도 · 변수 하나를 섞었을 때의 검증 점수 감소량 (분류 F1 / 회귀 R²)"
    )
    st.altair_chart(
        alt.Chart(imp)
        .mark_bar(color="#167b80")
        .encode(
            y=alt.Y("공정 인자:N", sort="-x"),
            x="점수 감소:Q",
            tooltip=["공정 인자", "점수 감소"],
        ),
        width="stretch",
    )


def residual_view(m, key):
    y, p = m["actual"], m["predicted"]
    chart, controls = st.columns([2, 1])
    with controls:
        low = st.number_input("잔차 하한 (Å)", value=-40.0, key=key + "low")
        high = st.number_input("잔차 상한 (Å)", value=40.0, key=key + "high")
        if low >= high:
            st.error("상한은 하한보다 커야 합니다.")
            return
        ok = ((y - p) >= low) & ((y - p) <= high)
        st.metric("허용 오차 충족률", f"{ok.mean():.2%}")
        st.caption(f"충족 {ok.sum():,}장　·　초과 {(~ok).sum():,}장")
    with chart:
        frame = pd.DataFrame(
            {
                "실측 (Å)": y,
                "예측 (Å)": p,
                "잔차 (Å)": y - p,
                "판정": np.where(ok, "충족", "초과"),
            }
        )
        points = (
            alt.Chart(frame)
            .mark_circle(size=35, opacity=0.65)
            .encode(
                x=alt.X("실측 (Å):Q", scale=alt.Scale(zero=False)),
                y=alt.Y("예측 (Å):Q", scale=alt.Scale(zero=False)),
                color=alt.Color(
                    "판정:N",
                    scale=alt.Scale(
                        domain=["충족", "초과"], range=["#167b80", "#d65131"]
                    ),
                ),
                tooltip=list(frame.columns),
            )
        )
        bounds = [min(y.min(), p.min()), max(y.max(), p.max())]
        line = (
            alt.Chart(pd.DataFrame({"x": bounds}))
            .mark_line(strokeDash=[5, 4], color="#888888")
            .encode(x="x:Q", y="x:Q")
        )
        st.altair_chart((line + points).properties(height=265), width="stretch")
        st.caption(
            "점선은 실측값과 예측값이 같은 지점입니다. 잔차는 실측값에서 예측값을 뺀 값입니다."
        )
    pack = m
    if m.get("group") is None:
        return
    with st.expander("조건별 예측 오차"):
        rows = []
        for g in np.unique(pack["group"]):
            mask = pack["group"] == g
            rows.append(
                {
                    "구분": g,
                    "수량": mask.sum(),
                    "MAE (Å)": np.abs(y[mask] - p[mask]).mean(),
                    "RMSE (Å)": np.sqrt(np.mean((y[mask] - p[mask]) ** 2)),
                    "충족률 (%)": ok[mask].mean() * 100,
                }
            )
        st.dataframe(pd.DataFrame(rows).round(2), hide_index=True)
        st.caption(
            "기준 설정값과 다른 조건은 Split으로 추정합니다. 기준 조건에서 두께 또는 Particle이 판정 범위를 벗어나면 이상으로 구분합니다."
        )


def read_csv(data):
    try:
        return pd.read_csv(io.BytesIO(data), encoding="utf-8-sig")
    except UnicodeDecodeError:
        return pd.read_csv(io.BytesIO(data), encoding="cp949")


def export(df, name, caption):
    st.download_button(
        caption, df.to_csv(index=False).encode("utf-8-sig"), name, "text/csv", key=name
    )


def digest(value):
    return hashlib.sha256(value).hexdigest()


def label(d, limits, selected):
    if A in selected:
        d[A] = (~d[TH].between(*limits[TH])).astype(int)
    if B in selected:
        d[B] = (d[PC] > limits[PC][0]).astype(int)
    if A in selected and B in selected:
        d[BOTH] = d[A] | d[B]


def prepare_data(raw, opts):
    d = raw.drop(columns=list(LABELS), errors="ignore").copy()
    if opts["dropna"]:
        d = d.dropna()
    if opts["dedup"]:
        d = d.drop_duplicates()
    if d.empty:
        raise ValueError("전처리 후 남은 행이 없습니다.")
    constants = [k for k in d if d[k].nunique(dropna=False) == 1]
    if opts["fixed"]:
        d = d.drop(
            columns=[
                k for k in constants if k not in KEY + POST + ["PRE PC", "PRE THK AVG"]
            ]
        )
    if opts["th"]:
        check(d, ["POST THK AVG", "PRE THK AVG"])
        d[TH] = d["POST THK AVG"] - d["PRE THK AVG"]
    if opts["pc"]:
        check(d, ["POST PC", "PRE PC"])
        d[PC] = d["POST PC"] - d["PRE PC"]
        if opts["clip"]:
            d[PC] = d[PC].clip(lower=0)
    return d, constants


def labeling_pro(parts, selected, sigmas, manual):
    tr = parts[0]
    limits = {}
    for t, k in [(A, TH), (B, PC)]:
        if t not in selected:
            continue
        mu = float(tr[k].mean())
        width = float(sigmas[k] * tr[k].std())
        limits[k] = manual.get(k, [mu - width, mu + width] if k == TH else [mu + width])
        if not np.isfinite(limits[k]).all():
            raise ValueError("판정 범위를 계산할 수 없습니다.")
    if TH in limits and limits[TH][0] >= limits[TH][1]:
        raise ValueError("두께 상한은 하한보다 커야 합니다.")
    for d in parts:
        label(d, limits, selected)
    return limits


def preview_table(frame):
    st.dataframe(frame, height=270, hide_index=True, width="stretch")


def dataset(file):
    if file is None:
        return None
    data = file.getvalue()
    name = file.name
    raw = read_csv(data)
    if raw.empty:
        raise ValueError("빈 CSV입니다.")
    return raw, name, digest(data)


def correlation(raw):
    st.subheader("변수 간 상관관계")
    data = raw.drop(columns=KEY, errors="ignore").select_dtypes(include="number").copy()
    for target, post, pre in [(TH,"POST THK AVG","PRE THK AVG"), (PC,"POST PC","PRE PC")]:
        if post in data and pre in data:
            data[target] = data[post] - data[pre]
    data = data.replace([np.inf, -np.inf], np.nan)
    cols = [k for k in data if data[k].nunique() > 1]
    if len(cols) < 2:
        st.info("값이 변하는 수치형 변수가 두 개 이상 필요합니다.")
        return
    st.caption("원본 기준 피어슨 상관계수 · 증가량은 POST − PRE로 계산하며 음수를 유지합니다. 변수 쌍별로 결측치를 제외합니다.")
    defaults = [k for k in [TH,PC,"RF Power","Chamber pressure","Precursor flow rate","Main process time","Chuck center temp","PRE PC","PRE THK AVG"] if k in cols]
    chosen = st.multiselect("히트맵 변수", cols, default=defaults if len(defaults)>=2 else cols[:8],
                            format_func=lambda k: LABELS.get(k,k), max_selections=16)
    if len(chosen) < 2:
        st.info("두 변수 이상을 선택하세요.")
        return
    matrix = data[chosen].corr().rename(index=LABELS, columns=LABELS)
    names = matrix.columns.tolist()
    long = pd.DataFrame([{"x":x,"y":y,"r":matrix.loc[y,x]} for y in names for x in names])
    base = alt.Chart(long).encode(
        x=alt.X("x:N", sort=names, title=None, axis=alt.Axis(orient="top",labelAngle=-35,labelLimit=210)),
        y=alt.Y("y:N", sort=names, title=None, axis=alt.Axis(labelLimit=210)),
        tooltip=["x:N","y:N",alt.Tooltip("r:Q",format=".4f")])
    cells = base.mark_rect(stroke="white").encode(color=alt.Color("r:Q",title="r",
        scale=alt.Scale(domain=[-1,0,1],range=["#184e92","#f7f8f9","#ac321e"])))
    labels = base.mark_text(fontSize=11).encode(text=alt.Text("r:Q",format=".2f"),
        color=alt.condition("abs(datum.r)>0.60",alt.value("white"),alt.value("#152639")))
    chart = cells + labels if len(names)<=10 else cells
    st.altair_chart(chart.properties(height=37*len(names)),width="stretch")
    st.caption("파란색은 음의 상관, 빨간색은 양의 상관입니다. 상관계수만으로 인과관계를 판단할 수 없습니다.")


def dashboard(raw):
    cards = st.columns(4)
    for card, title, count in zip(
        cards,
        ["전체 행", "전체 열", "결측 포함 행", "중복 행"],
        [
            len(raw),
            len(raw.columns),
            raw.isna().any(axis=1).sum(),
            raw.duplicated().sum(),
        ],
    ):
        card.metric(title, f"{count:,}")
    if "LOT" in raw:
        st.caption(f"LOT {raw['LOT'].nunique():,}개")
    st.subheader("원본 데이터")
    preview_table(raw)
    correlation(raw)
    st.subheader("변수별 현황")
    summary = pd.DataFrame(
        {
            "자료형": raw.dtypes.astype(str),
            "결측 수": raw.isna().sum(),
            "고유값 수": raw.nunique(),
            "고정값": [
                str(raw[k].dropna().iloc[0]) if raw[k].nunique() == 1 else ""
                for k in raw
            ],
        }
    )
    st.dataframe(summary, width="stretch")
    with st.expander("기초 통계"):
        st.dataframe(raw.describe(include="all").T, width="stretch")
    k = st.selectbox("분포 확인", list(raw))
    v = raw[k].dropna()
    if v.empty:
        st.info("유효한 값이 없습니다.")
    elif pd.api.types.is_numeric_dtype(v) and v.nunique() > 20:
        st.altair_chart(
            alt.Chart(v.to_frame())
            .mark_bar(color="#167b80")
            .encode(
                x=alt.X(field=k, type="quantitative", bin=alt.Bin(maxbins=40)),
                y="count()",
            ),
            width="stretch",
        )
    else:
        st.bar_chart(v.astype(str).value_counts().head(20), color="#167b80")


def preprocessing(raw, name, checksum, page):
    setup = page == 1
    th = {"PRE THK AVG", "POST THK AVG"} <= set(raw)
    pc = {"PRE PC", "POST PC"} <= set(raw)
    opts = st.session_state.setdefault(
        "options_" + checksum,
        dict(dropna=True, dedup=True, fixed=True, th=th, pc=pc, clip=True),
    )
    if setup:
        st.subheader("전처리 항목")
        a, b, c = st.columns(3)
        neg = (
            (
                pd.to_numeric(raw["POST PC"], errors="coerce")
                < pd.to_numeric(raw["PRE PC"], errors="coerce")
            ).sum()
            if pc
            else 0
        )
        for col, k, title, enabled in [
            (a, "dropna", f"결측 행 제거 ({raw.isna().any(axis=1).sum():,}행)", True),
            (b, "dedup", f"완전 중복 행 제거 ({raw.duplicated().sum():,}행)", True),
            (c, "fixed", "고정 변수 제거", True),
            (a, "th", "추가 증착량 계산", th),
            (b, "pc", "Particle 증가량 계산", pc),
            (c, "clip", f"음수 증가량을 0으로 변경 ({neg}행)", pc and opts["pc"]),
        ]:
            opts[k] = col.checkbox(
                title,
                opts[k],
                key="opt_" + checksum + k,
                disabled=not (opts["pc"] if k == "clip" else enabled),
            )
    opts = dict(opts)
    state = st.session_state
    if setup:
        st.caption("괄호 안은 원본 CSV에서 각 조건에 해당하는 행 수입니다. 같은 행이 여러 항목에 포함될 수 있습니다.")
        if st.button("전처리 실행", type="primary", width="stretch"):
            state.pop("processed13", None)
            d, constants = prepare_data(raw, opts)
            state["processed13"] = (checksum, opts, d, constants)
            st.success(f"전처리 완료 · {len(raw):,}행 → {len(d):,}행")
    saved = state.get("processed13")
    if saved is None or saved[0] != checksum or saved[1] != opts:
        state.pop("last_cfg", None)
        st.info("항목을 선택하고 전처리 실행을 눌러주세요." if setup else "데이터 전처리 메뉴에서 전처리 실행을 먼저 눌러주세요.")
        return None
    d, constants = saved[2].copy(), saved[3]
    if setup:
        fixed = ", ".join(
            f"{k} = {raw[k].dropna().iloc[0] if raw[k].notna().any() else '결측'}"
            for k in constants
        )
        st.info("고정값 감지　" + (fixed or "없음"))
        st.caption(
            f"전처리 후 {len(d):,}행 × {d.shape[1]}열　·　기존 라벨은 제외하고 분류 학습 메뉴에서만 생성합니다. 식별자와 목표 계산용 계측 열은 보존합니다."
        )
        with st.expander("전처리 전후 비교"):
            for col, title, frame in zip(
                st.columns(2), ["원본", "전처리 결과"], [raw, d]
            ):
                with col:
                    st.write(title)
                    preview_table(frame)
            export(d, "processed13.csv", "전처리 결과 저장")
    if len(d) < 40:
        raise ValueError(
            "현재 학습 비율 범위에서 검증·시험을 각각 2장 이상 확보하려면 40행 이상이 필요합니다."
        )
    pct = st.slider("학습 비율 (%)", 50, 90, 70, 5, key="keep_pct")
    st.caption(
        "전처리와 두 학습 메뉴에서 학습 비율을 공유합니다. 나머지는 검증과 시험에 최대한 균등하게 배정합니다. 묶음 크기에 따라 실제 비율이 달라질 수 있습니다."
    )
    mode = st.selectbox("데이터 분할 방식", MODES, key="keep_split")
    parts = split_data(d, pct, mode)
    st.caption({"무작위":"웨이퍼별 무작위 배정 · 같은 LOT가 여러 구간에 포함될 수 있습니다.",
                "LOT별":"LOT 단위로 무작위 배정합니다. 같은 LOT는 한 구간에만 속합니다.",
                "시간순":"TKIN time 순서로 과거부터 학습 → 검증 → 시험에 배정합니다. 동일 시각은 함께 유지합니다."}[mode])
    counts = []
    for title, block in zip(["학습","검증","시험"], parts):
        row = {"구간":title,"웨이퍼 수":len(block),"실제 비율 (%)":round(len(block)*100/len(d),2)}
        if "LOT" in block:
            row["LOT 수"] = block["LOT"].nunique()
        if mode == "시간순":
            row["시작 시각"] = str(block["TKIN time"].iloc[0])
            row["종료 시각"] = str(block["TKIN time"].iloc[-1])
        counts.append(row)
    st.dataframe(pd.DataFrame(counts), hide_index=True, width="stretch")
    tr, va, te = parts
    if page != 2:
        cfg = dict(source=name, digest=checksum, split=mode, pct=pct, opts=opts,
                   limits={}, sigmas={}, manual={}, sizes=[len(x) for x in parts])
        return parts, cfg, [k for k in (TH, PC) if k in d]
    st.subheader("양·불량 라벨링")
    st.caption(f"학습 {len(tr):,}장 기준으로 판정 경계를 계산합니다.")
    selected = []
    manual = {}
    sigmas = {TH: 3.0, PC: 3.0}
    panels = st.columns(2)
    for col, t, k in zip(panels, [A, B], [TH, PC]):
        with col:
            if k not in d:
                st.caption(LABELS[k] + " 계산을 켜면 라벨링할 수 있습니다.")
                continue
            if not st.checkbox(
                LABELS[t] + " 라벨 생성", True, key="keep_" + t + "_use"
            ):
                continue
            selected.append(t)
            if st.toggle("직접 규격 입력", key="keep_" + t + "_direct"):
                if k == TH:
                    l, h = st.columns(2)
                    manual[k] = [
                        l.number_input("두께 하한 (Å)", value=3800.0, key="keep_low"),
                        h.number_input("두께 상한 (Å)", value=4200.0, key="keep_high"),
                    ]
                else:
                    manual[k] = [
                        st.number_input(
                            "Particle 상한",
                            value=200.0,
                            min_value=0.0,
                            key="keep_upper",
                        )
                    ]
            else:
                sigmas[k] = st.slider(
                    "두께 양측 σ 배수" if k == TH else "Particle 상측 σ 배수",
                    1.0,
                    5.0,
                    3.0,
                    0.1,
                    key="keep_sigma" + k,
                )
    limits = labeling_pro(parts, selected, sigmas, manual)
    label(d, limits, selected)
    for col, t, k in zip(panels, [A, B], [TH, PC]):
        if t not in selected:
            continue
        with col:
            histogram(tr[k], limits[k], LABELS[k])
            n = int(tr[t].sum())
            st.write(
                ("정상 범위 " if k == TH else "상한 ")
                + " ~ ".join(f"{v:,.2f}" for v in limits[k])
            )
            st.caption(f"학습 양품 {len(tr)-n:,}장　불량 {n:,}장 ({n/len(tr):.2%})")
    targets = [t for t in LABELS if t in d]
    with st.expander("라벨링 결과 확인 및 다운로드"):
        tags = [t for t in CLASSES if t in d]
        st.markdown("#### 최종 데이터")
        if tags:
            st.caption(
                "0 = 양품, 1 = 불량. 종합 불량은 두께 또는 Particle 중 하나라도 불량인 경우입니다."
            )
            choice = st.selectbox(
                "표시할 행", ["전체"] + tags, format_func=lambda k: LABELS.get(k, k)
            )
            subset = d if choice == "전체" else d[d[choice] == 1]
        else:
            subset = d
        ordered = [k for k in KEY if k in d] + targets
        view = subset[ordered + [k for k in d if k not in ordered]]
        st.caption(
            f"표시 {len(view):,}장 / 전처리 후 {len(d):,}장　·　필터는 학습 데이터에 영향을 주지 않습니다."
        )
        preview_table(view)
        export(view, "labeled13.csv", "표시 데이터 CSV 저장")
    cfg = dict(
        source=name,
        digest=checksum, split=mode,
        pct=pct,
        opts=opts,
        limits=limits,
        sigmas=sigmas,
        manual=manual,
        sizes=[len(x) for x in parts],
    )
    return parts, cfg, targets


def save_run(pack):
    # 학습에 성공한 실행만 목록에 추가. 이전 실행은 덮어쓰지 않습니다.
    HISTORY.mkdir(exist_ok=True)
    rid = datetime.now().strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:6]
    meta = {"id": rid, "cfg": pack["cfg"], "models": {}}
    with tempfile.TemporaryDirectory(dir=HISTORY) as tmp:
        dst = Path(tmp) / "run"
        dst.mkdir()
        for t, m in pack["models"].items():
            joblib.dump(m, dst / (t + ".pkl"))
            meta["models"][t] = {
                k: m[k] for k in ["name", "criterion", "metrics", "ratio"]
            }
        (dst / "info.json").write_text(
            json.dumps(meta, ensure_ascii=False, default=float), encoding="utf-8"
        )
        os.replace(dst, HISTORY / rid)
    return meta


def runs():
    output = []
    for path in sorted(HISTORY.glob("*/info.json"), reverse=True):
        try:
            item = json.loads(path.read_text(encoding="utf-8"))
            if item["id"] == path.parent.name:
                output.append(item)
        except (OSError, ValueError, KeyError):
            continue
    return output


@st.cache_resource(show_spinner=False, max_entries=12)
def restore(rid, t):
    # 로컬 애플리케이션이 저장한 모델만 사용합니다. 외부 pkl 업로드는 받지 않습니다.
    return joblib.load(HISTORY / rid / (t + ".pkl"))


def train_all(
    parts,
    cfg,
    tasks,
    features,
    cls,
    reg,
    criterion,
    floor,
    score,
    scale,
    weighted,
    optimize=False,
):
    tr, va, te = parts
    if not features or not tasks:
        raise ValueError("입력 변수와 예측 대상을 하나 이상 선택하세요.")
    for d in parts:
        check(d, features)
    cfg = dict(
        cfg,
        features=features,
        tasks=tasks,
        scale=scale,
        weighted=weighted,
        optimize=optimize,
        cls=cls,
        reg=reg,
        criterion=criterion,
        floor=floor,
        score=score,
    )
    allowed = {k: sorted(tr[k].unique().tolist()) for k in features if k in CAT}
    for k, values in allowed.items():
        if not va[k].isin(values).all() or not te[k].isin(values).all():
            raise ValueError(
                k
                + "에 학습하지 못한 범주가 있습니다. 분할 비율이나 입력 변수를 확인하세요."
            )
    defaults = {
        k: (tr[k].mode().iloc[0] if k in CAT else float(tr[k].median()))
        for k in features
    }
    pack = {"cfg": cfg, "models": {}}
    for t in tasks:
        regression = t not in CLASSES
        candidates = reg if regression else cls
        if not candidates:
            raise ValueError(LABELS[t] + "의 후보 모델을 하나 이상 선택하세요.")
        key = score if regression else criterion
        if t == TH and key != "R²":
            key += " (Å)"
        scores, m = fit_models(
            parts,
            t,
            key,
            0 if regression else floor,
            features,
            candidates,
            scale,
            weighted,
            optimize,
        )
        if m is None:
            raise ValueError(
                LABELS[t]
                + "에서 최소 Recall을 충족한 후보가 없습니다. 설정을 조정하세요."
            )
        m.update(
            allowed=allowed,
            defaults=defaults,
            cfg=cfg,
            group=groups(te) if t == TH else None,
        )
        y = te[t].to_numpy()
        pred = predict(m, te)
        m.update(
            actual=y, predicted=pred, metrics=metrics(y, pred, regression, t == PC)
        )
        m["ranges"] = {k: (float(tr[k].min()), float(tr[k].max())) for k in features if k not in CAT}
        m["performance"] = []
        for title, block in zip(["학습", "검증", "시험"], parts):
            scores = m["metrics"] if block is te else metrics(block[t], predict(m, block), regression, t == PC)
            row = {"구간": title, "웨이퍼 수": len(block)}
            if not regression:
                row["실제 불량 수"] = int(block[t].sum())
            m["performance"].append({**row, **scores})
        pack["models"][t] = m
    return save_run(pack)


def limit_text(cfg):
    a = cfg["limits"]
    result = []
    for k in (TH, PC):
        if k not in a:
            continue
        method = "직접" if k in cfg["manual"] else f"{cfg['sigmas'][k]:g}σ"
        result.append(
            ("두께 " if k == TH else "Particle 상한 ")
            + " ~ ".join(f"{x:.2f}" for x in a[k])
            + f" ({method})"
        )
    return "　".join(result) or "규격 미적용"


def history(items):
    if not items:
        return
    rows = []
    for r in items:
        c = r["cfg"]
        for t, m in r["models"].items():
            rows.append(
                {
                    "실행": r["id"],
                    "과제": LABELS[t],
                    "선정 모델": m["name"],
                    "지표": m["criterion"],
                    "시험 점수": round(m["metrics"][m["criterion"]], 5),
                    "최적화": c.get("optimize", False),
                    "변수 수": len(c["features"]),
                    "분할 방식": method(c),
                    "학습 비율": c["pct"],
                    "판정 기준": limit_text(c),
                    "표준화": c["scale"],
                    "불량 가중치": m["ratio"] if m["name"] != "KNN" else None,
                    "파일": c["source"],
                    "데이터 ID": c["digest"][:10],
                    "입력 변수": ", ".join(c["features"]),
                }
            )
    with st.expander("학습 이력 비교"):
        st.caption(
            "같은 데이터, 분할, 과제와 판정 기준의 점수를 비교하세요. 점수는 별도 시험 결과입니다."
        )
        frame = pd.DataFrame(rows)
        st.dataframe(frame, hide_index=True, width="stretch")
        export(frame, "training_history13.csv", "학습 이력 다운로드")


def show_run(item, config):
    cfg = item["cfg"]
    if config is None or method(config) != method(cfg) or any(
        config[k] != cfg[k] for k in ("digest", "pct", "opts", "limits")
    ):
        st.warning(
            "현재 전처리 설정과 다른 저장 결과입니다. 변경 사항은 재학습 후 적용됩니다."
        )
    st.caption(
        f"{cfg['source']}　·　{method(cfg)} · 목표 학습 {cfg['pct']}%　·　입력 {len(cfg['features'])}개　·　{limit_text(cfg)}"
    )
    rows = []
    for t, v in item["models"].items():
        rows.append(
            {
                "예측 대상": LABELS[t],
                "선정 모델": v["name"],
                "선정 기준": v["criterion"],
                "시험 점수": round(v["metrics"][v["criterion"]], 5),
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    selected = st.radio(
        "상세 결과",
        list(item["models"]),
        format_func=LABELS.get,
        horizontal=True,
        key="detail" + item["id"],
    )
    m = restore(item["id"], selected)
    st.write("선정 설정 · " + m.get("setting", "기본"))
    if "performance" in m:
        st.markdown("#### 학습·검증·시험 성능 비교")
        table = pd.DataFrame(m["performance"])
        st.dataframe(table.round(5), hide_index=True, width="stretch")
        if "실제 불량 수" in table and (table["실제 불량 수"] == 0).any():
            st.warning("실제 불량이 없는 구간의 Recall과 F1은 0으로 표시되며 불량 검출력을 평가할 수 없습니다.")
        st.caption("검증 점수로 모델을 선정합니다. 학습 성능만 높다면 과적합이나 구간별 데이터 분포 차이를 확인하세요.")
    else:
        st.caption("이전 버전의 모델은 시험 성능만 저장돼 있습니다. 세 구간을 비교하려면 다시 학습하세요.")
        st.dataframe(pd.DataFrame([m["metrics"]]).round(5), hide_index=True, width="stretch")
    detail(m)
    if selected == TH:
        residual_view(m, "test9")
    elif selected == PC:
        st.scatter_chart(
            pd.DataFrame({"실측": m["actual"], "예측": m["predicted"]}),
            x="실측",
            y="예측",
        )
    with st.expander("저장된 학습 조건"):
        st.write("변수　" + ", ".join(cfg["features"]))
        st.write(
            "후보　" + ", ".join(cfg["cls"] if selected in CLASSES else cfg["reg"])
        )
        st.write("표준화 적용" if cfg["scale"] else "표준화 미적용")
        if m["ratio"]:
            st.write(
                "KNN 기본 투표"
                if m["name"] == "KNN"
                else f"불량 가중치 {m['ratio']:.3f}"
            )


def selector(title, options, default, key):
    a, b = st.columns(2)
    if a.button("전체 선택", key=key + "all", width="stretch"):
        st.session_state[key] = list(options)
    if b.button("전체 해제", key=key + "none", width="stretch"):
        st.session_state[key] = []
    if key in st.session_state and any(v not in options for v in st.session_state[key]):
        st.session_state[key] = [v for v in st.session_state[key] if v in options]
    return st.multiselect(
        title,
        options,
        default=default if key not in st.session_state else None,
        key=key,
    )


def compatible_run(a, b):
    return method(a) == method(b) and all(a[k] == b[k] for k in ("digest","opts","features","pct")) and all(
        a["limits"].get(k,v) == v for k,v in b["limits"].items())


def training(context, regression):
    parts, cfg, targets = context
    tr = parts[0]
    prefix = "keep_reg_" if regression else "keep_cls_"
    targets = [t for t in targets if (t in (TH, PC)) == regression]
    task_key = prefix + "tasks"
    if any(t not in targets for t in st.session_state.get(task_key, [])):
        del st.session_state[task_key]
    if not targets:
        st.info("전처리 메뉴에서 예측 대상 계산을 켜세요." if regression else "전처리에서 대상 계산을 켜고 위에서 라벨 생성을 선택하세요.")
        return
    st.subheader("학습 설정")
    tasks = st.multiselect(
        "예측 대상 (복수 선택)",
        targets,
        default=[t for t in targets if t != BOTH],
        format_func=LABELS.get,
        key=prefix + "tasks",
    )
    if regression:
        st.caption(
            "추가 증착량(Å)과 Particle 증가량(개)의 실측값을 학습합니다."
        )
    else:
        st.caption(
            "종합 불량은 두께 또는 파티클 중 하나라도 기준을 벗어나면 불량입니다."
        )
    available = [k for k in FEATURES + [EDGE] if k in tr and tr[k].nunique() > 1]
    with st.expander(f"입력 변수 선택 · 사용 가능 {len(available)}개"):
        st.caption("사후 계측값, 정답, 식별 정보, 고정값은 제외합니다.")
        features = selector("입력 변수", available, available, prefix + "features")
    st.caption(
        f"입력 {len(features)}개　·　학습 / 검증 / 시험 "
        + " / ".join(str(n) for n in cfg["sizes"])
        + "장"
    )
    options = list(regressors() if regression else classifiers(1))
    models = selector("후보 모델", options, options, prefix + "models")
    criterion, floor, score, weighted = "F1", 0.0, "R²", 1.0
    left, right = st.columns(2)
    with left:
        if regression:
            score = st.selectbox(
                "회귀 선정 기준", ["R²", "MAE", "RMSE"], key=prefix + "metric"
            )
            st.caption("R²는 최댓값, MAE와 RMSE는 최솟값을 선택합니다.")
        else:
            criterion = st.selectbox(
                "분류 선정 기준",
                ["F1", "Recall", "Precision", "Accuracy", "최소 Recall 충족 후 F1"],
                key=prefix + "metric",
            )
            if criterion.startswith("최소"):
                floor = st.slider(
                    "최소 Recall", 0.0, 1.0, 0.9, 0.01, key=prefix + "floor"
                )
                criterion = "F1"
            mode = st.radio(
                "불량 가중치",
                ["자동 균형", "직접 입력", "미적용"],
                horizontal=True,
                key=prefix + "mode",
            )
            if mode == "직접 입력":
                weighted = st.number_input(
                    "양품 1건 대비 불량 1건의 가중치",
                    min_value=0.01,
                    value=5.0,
                    step=0.5,
                    key=prefix + "weight",
                )
            elif mode == "자동 균형":
                weighted = "auto"
                for t in tasks:
                    n = int(tr[t].sum())
                    if n:
                        st.caption(
                            f"{LABELS[t]} · 양품 1 / 불량 {(len(tr)-n)/n:.3f}배 (총 가중치 동일)"
                        )
            if "KNN" in models:
                st.caption("KNN은 불량 가중치가 적용되지 않습니다.")
    with right:
        scale = st.checkbox("수치형 변수 표준화", True, key=prefix + "scale")
        optimize = st.checkbox("하이퍼파라미터 최적화", key=prefix + "tune")
        st.caption(
            "기본 설정과 추가 설정을 검증 데이터로 비교하고 선정 모델만 시험합니다."
        )
        if optimize:
            for name in models:
                st.caption(
                    name
                    + " · "
                    + ", ".join(
                        f"{k}={v}" for p in variants(name, True) for k, v in p.items()
                    )
                )
    extras = []
    if not regression:
        existing = {t for r in runs() if compatible_run(dict(cfg, features=features),r["cfg"]) for t in r["models"]}
        extras = [t for t in (TH,PC) if t in tr and t not in existing]
        if extras:
            st.info("신규 예측에 필요한 " + ", ".join(LABELS[t] for t in extras) + " 회귀모델이 없어 선형회귀를 함께 학습합니다. 별도 회귀 학습 메뉴에서 다른 모델도 비교할 수 있습니다.")
        else:
            st.caption("신규 예측에서 같은 조건으로 저장한 회귀모델을 자동 연결합니다.")
    n = len(tasks) * sum(len(list(variants(m, optimize))) for m in models)
    if n:
        n += len(extras)*len(list(variants("LinearRegression",optimize)))
    if st.button(
        f"학습 시작 ({n}회)",
        type="primary",
        width="stretch",
        disabled=not n or not features,
    ):
        with st.spinner("후보를 비교하고 대상별 최적 모델을 저장합니다."):
            item = train_all(
                parts,
                cfg,
                tasks + extras,
                features,
                [] if regression else models,
                models if regression else (["LinearRegression"] if extras else []),
                criterion,
                floor,
                score,
                scale,
                weighted,
                optimize,
            )
        st.session_state[prefix + "run"] = item["id"]
        st.session_state["predict_run9"] = item["id"]
        st.success("모델 저장 완료 · 신규 데이터 예측에서 사용할 수 있습니다.")


def select_run(items, key):
    by_id = {i["id"]: i for i in items}

    def caption(rid):
        r = by_id[rid]
        return (
            rid[:15]
            + "　"
            + " / ".join(LABELS[t] for t in r["models"])
            + "　"
            + method(r["cfg"]) + " · " + r["cfg"]["source"]
        )

    title = "함께 예측할 실행" if key.startswith("paired_") else "저장된 실행 선택"
    return by_id[st.selectbox(title, list(by_id), format_func=caption, key=key)]


def truth(frame, cfg):
    values = {}
    for k, post, pre in [
        (TH, "POST THK AVG", "PRE THK AVG"),
        (PC, "POST PC", "PRE PC"),
    ]:
        if post in frame and pre in frame:
            x = pd.to_numeric(frame[post], errors="coerce") - pd.to_numeric(
                frame[pre], errors="coerce"
            )
            values[k] = x.replace([np.inf, -np.inf], np.nan)
            if k == PC and cfg["opts"]["clip"]:
                values[k] = values[k].clip(lower=0)
        elif k in frame:
            values[k] = pd.to_numeric(frame[k], errors="coerce").replace(
                [np.inf, -np.inf], np.nan
            )
            if k == PC and cfg["opts"]["clip"]:
                values[k] = values[k].clip(lower=0)
    limits = cfg["limits"]
    if TH in values and TH in limits:
        x = values[TH]
        values[A] = (~x.between(*limits[TH])).astype(float).where(x.notna())
    if PC in values and PC in limits:
        x = values[PC]
        values[B] = (x > limits[PC][0]).astype(float).where(x.notna())
    if A in values and B in values:
        values[BOTH] = np.maximum(values[A], values[B])
    return values


def forecast(models, frame, cfg):
    if frame.empty:
        raise ValueError("예측할 행이 없습니다.")
    check(frame, cfg["features"])
    out = frame[[k for k in KEY[:2] if k in frame]].copy()
    if out.shape[1] == 0:
        out["행 번호"] = np.arange(1, len(frame) + 1)
    pred = {k: predict(m, frame) for k, m in models.items()}
    actual = truth(frame, cfg)
    if A in pred and B in pred:
        pred["OR"] = np.maximum(pred[A], pred[B])
    if "OR" in pred and BOTH in actual:
        actual["OR"] = actual[BOTH]
    for k, v in pred.items():
        title = OUTPUT[k]
        out[title] = v.round(2) if k in (TH, PC) else np.where(v == 1, "불량", "정상")
    for k, pre, title in [(TH,"PRE THK AVG","예상 공정 후 두께 (Å)"),(PC,"PRE PC","예상 공정 후 파티클 수 (개)")]:
        if k in pred and pre in frame:
            out[title] = (pd.to_numeric(frame[pre],errors="coerce") + pred[k]).round(2)
    for k in (TH, PC):
        if k in pred and k in cfg["limits"]:
            lim = cfg["limits"][k]
            bad = pred[k] > lim[-1]
            if k == TH:
                bad |= pred[k] < lim[0]
            out[LABELS[k] + " 예측 판정"] = np.where(bad, "불량", "정상")
            if k in actual:
                y = actual[k]
                abnormal = (y > lim[-1]) | ((y < lim[0]) if k == TH else False)
                out[LABELS[k] + " 실측 판정"] = np.where(
                    y.isna(), "미계측", np.where(abnormal, "불량", "정상")
                )
    for k, v in pred.items():
        if k not in actual:
            continue
        y = actual[k]
        title = OUTPUT[k]
        if k in (TH, PC):
            out[title + " 실측"] = y.round(2)
            out[title + " 잔차"] = (y - v).round(2)
        else:
            out[title + " 실측"] = np.select(
                [y.eq(1), y.eq(0)], ["불량", "정상"], default="미계측"
            )
            out[title + " 비교"] = np.select(
                [y.isna(), (v == 0) & y.eq(1), (v == 1) & y.eq(0)],
                ["미계측", "미검출", "과검출"],
                default="일치",
            )
    return out, pred, actual


OUTPUT = {
    A: "두께 판정",
    B: "Particle 판정",
    BOTH: "종합 판정(학습 모델)",
    TH: "예상 증착량 (Å)",
    PC: "예상 파티클 증가량 (개)",
    "OR": "종합 판정(두 조건 중 하나 이상)",
}


def comparison(pred, actual):
    keys = [k for k in pred if k in actual and actual[k].notna().any()]
    if not keys:
        st.caption("실측 비교가 필요하면 증착 전후 계측 열을 함께 입력하세요.")
        return
    st.subheader("실측값 비교")
    for k in keys:
        mask = actual[k].notna().to_numpy()
        y = actual[k].to_numpy()[mask]
        v = pred[k][mask]
        with st.expander(f"{OUTPUT[k]} · 실측 {len(v):,}장"):
            if k in (TH, PC):
                if len(v) > 1:
                    st.dataframe(
                        pd.DataFrame([metrics(y, v, True, k == PC)]).round(4),
                        hide_index=True,
                    )
                if k == TH:
                    residual_view({"actual": y, "predicted": v}, "new9")
                else:
                    st.scatter_chart(
                        pd.DataFrame({"실측": y, "예측": v}), x="실측", y="예측"
                    )
            else:
                cm = confusion_matrix(y, v, labels=[0, 1])
                st.write(f"미검출 {cm[1,0]}장 / 과검출 {cm[0,1]}장")
                st.dataframe(
                    pd.DataFrame(
                        cm,
                        index=["실제 정상", "실제 불량"],
                        columns=["예측 정상", "예측 불량"],
                    )
                )


def range_report(frame, ranges):
    rows = []
    for key, (low, high) in ranges.items():
        values = frame[key].to_numpy()
        for i in np.flatnonzero((values < low) | (values > high)):
            row = {"입력 행": int(i)+1}
            for col in ("LOT","WF"):
                if col in frame:
                    row[col] = frame[col].iloc[i]
            rows.append({**row, "변수":key, "입력값":values[i], "학습 최솟값":low, "학습 최댓값":high})
    return pd.DataFrame(rows)


def prediction(items, current):
    if not items:
        st.info("저장된 모델이 없습니다. 모델 학습 메뉴에서 먼저 학습하세요.")
        return
    item = select_run(items, "predict_run9")
    cfg = item["cfg"]
    if current is not None and (method(current) != method(cfg) or any(
        cfg[k] != current[k] for k in ("digest", "pct", "opts")
    )):
        st.warning(
            "현재 설정과 다른 저장 모델입니다. 아래 학습 당시 기준을 적용합니다."
        )
    st.caption(limit_text(cfg) + f"　·　{method(cfg)} · 목표 학습 {cfg['pct']}%")
    lookup = {t: item["id"] for t in item["models"]}
    # Add only missing targets from compatible saved runs, newest first.
    merged = dict(item["models"])
    for other in items:
        if not compatible_run(cfg, other["cfg"]):
            continue
        missing = [t for t in other["models"] if t not in merged]
        if not missing:
            continue
        for t in missing:
            lookup[t] = other["id"]
            merged[t] = other["models"][t]
        cfg = dict(cfg, **{k:{**other["cfg"][k], **cfg[k]} for k in ("limits","manual","sigmas")})
        st.caption("자동 연결 · " + ", ".join(LABELS[t] for t in missing) + " · " + other["id"])
    item = dict(item, models=merged, id="_".join(dict.fromkeys(lookup.values())))
    unavailable = [LABELS[t] for t in (TH,PC) if t not in merged]
    if unavailable:
        st.warning(", ".join(unavailable) + " 수치 모델이 없습니다. 전처리에서 해당 증가량을 계산하고 같은 조건으로 회귀모델을 학습하거나 v13에서 분류모델을 다시 학습하세요.")
    klist = [k for k in item["models"] if k not in (TH,PC)]
    selected = st.multiselect(
        "함께 표시할 판정 모델",
        klist,
        default=klist,
        format_func=lambda k: LABELS[k] + " / " + item["models"][k]["name"],
        key="use" + item["id"],
    ) if klist else []
    selected = [t for t in (TH,PC) if t in merged] + selected
    for t in (TH,PC):
        if t in merged:
            st.caption(f"{LABELS[t]} 자동 예측 · {merged[t]['name']}")
    if not selected:
        return
    if BOTH in selected and A in selected and B in selected:
        st.caption(
            "종합 학습 모델과 두 분류 결과를 합친 판정은 서로 다를 수 있어 별도 열로 표시합니다."
        )
    models = {k: restore(lookup[k], k) for k in selected}
    m = next(iter(models.values()))
    features = cfg["features"]
    with st.expander("필수 입력 열과 저장된 모델 성능"):
        st.write(", ".join(features))
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "대상": LABELS[k],
                        "모델": v["name"],
                        "지표": v["criterion"],
                        "시험 점수": v["metrics"][v["criterion"]],
                    }
                    for k, v in models.items()
                ]
            ),
            hide_index=True,
        )
        export(
            pd.DataFrame(columns=["LOT", "WF"] + features),
            "input_template13.csv",
            "입력 양식 다운로드",
        )
    mode = st.radio("입력 방식", ["CSV 업로드", "공정 조건 직접 입력"], horizontal=True)
    if mode == "CSV 업로드":
        file = st.file_uploader("신규 웨이퍼 CSV", type="csv", key="new_csv9")
        if not file:
            return
        data = file.getvalue()
        frame = read_csv(data)
        if digest(data) == cfg["digest"]:
            st.warning(
                "학습에 사용한 파일입니다. 이 결과를 신규 데이터 성능으로 해석하지 마세요."
            )
        check(frame, features)
    else:
        st.caption("초깃값은 학습 데이터의 중앙값 또는 최빈값입니다.")
        values = {}
        cols = st.columns(3)
        for i, k in enumerate(features):
            col = cols[i % 3]
            key = "manual" + item["id"] + k
            if k in CAT:
                choices = m["allowed"][k]
                values[k] = col.selectbox(
                    k, choices, index=choices.index(m["defaults"][k]), key=key
                )
            else:
                values[k] = col.number_input(
                    k, value=float(m["defaults"][k]), format="%.4f", key=key
                )
        for t, pre in [(TH,"PRE THK AVG"),(PC,"PRE PC")]:
            if t in selected and pre not in values:
                value = st.number_input(pre + " (공정 후 예상값 계산용, 선택)", value=None, min_value=0.0)
                if value is not None:
                    values[pre] = value
        frame = pd.DataFrame([values])
        data = frame.to_csv(index=False).encode()
    ranges = next((bundle["ranges"] for bundle in models.values() if "ranges" in bundle), None)
    if ranges is None:
        st.info("이전 모델에는 학습 범위가 저장돼 있지 않아 외삽을 확인할 수 없습니다. 재학습하면 확인할 수 있습니다.")
    else:
        report = range_report(frame, ranges)
        if not report.empty:
            st.warning(f"외삽 주의 · {report['입력 행'].nunique():,}개 행의 조건이 학습 범위를 벗어났습니다. 예측 신뢰도가 낮아질 수 있습니다.")
            st.dataframe(report, hide_index=True, width="stretch")
        st.caption("수치형 입력의 개별 최솟값과 최댓값을 확인합니다. 변수 조합이 학습에 포함됐는지는 판단하지 않습니다.")
    token = (item["id"], tuple(selected), digest(data))
    if st.button("예측 실행", type="primary", width="stretch"):
        st.session_state["prediction9"] = (token, forecast(models, frame, cfg))
    cached = st.session_state.get("prediction9")
    if not cached or cached[0] != token:
        return
    out, pred, actual = cached[1]
    if len(out) == 1:
        for titles in [(OUTPUT[TH], OUTPUT[PC]), ("예상 공정 후 두께 (Å)", "예상 공정 후 파티클 수 (개)")]:
            for col, title in zip(st.columns(2), titles):
                if title in out and pd.notna(out[title].iloc[0]):
                    col.metric(title, f"{out[title].iloc[0]:,.2f}")
    if TH in pred or PC in pred:
        st.caption("공정 후 예상값은 공정 전 측정값에 예측 증가량을 더한 값입니다. 공정 전 값이 있어야 표시됩니다.")
    flags = [k for k in ["OR", BOTH, A, B] if k in pred]
    view = out
    if flags:
        flag = st.selectbox("집계 기준", flags, format_func=OUTPUT.get)
        bad = pred[flag] == 1
        for c, t, v in zip(
            st.columns(4),
            ["전체", "예상 양품", "예상 불량", "예상 불량률"],
            [len(out), int((~bad).sum()), int(bad.sum()), f"{bad.mean():.2%}"],
        ):
            c.metric(t, v)
        st.caption(f"예상 양품률 {1-bad.mean():.2%}")
        opts = ["전체", "불량 예측만"]
        if flag in actual:
            opts += ["미검출", "과검출"]
        filt = st.radio("결과 필터", opts, horizontal=True)
        if filt == "불량 예측만":
            view = out.loc[bad]
        if filt in ["미검출", "과검출"]:
            view = out[out[OUTPUT[flag] + " 비교"] == filt]
    if not view.empty and flags and len(view) <= 10000:
        display = view.style.map(
            lambda v: (
                "background-color:#ffe2de;color:#ab201c;font-weight:bold"
                if v == "불량"
                else ""
            ),
            subset=[OUTPUT[k] for k in flags],
        )
    else:
        display = view
    st.dataframe(display, hide_index=True, width="stretch")
    export(view, "predictions13.csv", "예측 결과 CSV 저장")
    comparison(pred, actual)


def run():
    st.set_page_config(
        page_title="PECVD | FDC · VM", layout="wide", initial_sidebar_state="expanded"
    )
    pages = [
        "데이터 대시보드",
        "데이터 전처리",
        "양/불량 판단 모델 학습",
        "파티클·두께 증착량 예측 모델 학습",
        "신규 데이터 예측",
    ]
    st.sidebar.caption("PECVD · v13 | CSV 직접 업로드")
    page = pages.index(st.sidebar.radio("메뉴", pages))
    st.header(pages[page])
    # 메뉴 이동 시 학습 설정을 보존하고, 업로드 위젯은 같은 위치에서 유지한다.
    for key in list(st.session_state):
        active = (
            page == 2
            if key.startswith("keep_cls_")
            else page == 3 if key.startswith("keep_reg_") else page in (1, 2, 3)
        )
        if not active and key.startswith("keep_") and not key.endswith(("all", "none")):
            st.session_state[key] = st.session_state[key]
    if page:
        st.markdown(
            "<style>.st-key-source10{display:none}</style>", unsafe_allow_html=True
        )
    with st.container(key="source10"):
        file = st.file_uploader("학습용 CSV 업로드", type="csv", key="train_upload13")
    current_digest = digest(file.getvalue()) if file is not None else None
    if current_digest != st.session_state.get("active_digest"):
        for key in list(st.session_state):
            if key in ("last_cfg", "prediction9", "predict_run9", "processed13", "loaded13") or key.startswith(("keep_", "opt_", "options_")):
                del st.session_state[key]
        st.session_state["active_digest"] = current_digest
    errors = (ValueError, KeyError, OSError, ImportError, EOFError, TypeError)
    if page == 4:
        try:
            prediction(runs(), st.session_state.get("last_cfg"))
        except errors as e:
            st.error(str(e))
        return
    if file is None:
        st.info("학습용 CSV를 업로드하면 데이터가 표시됩니다." if page == 0 else "데이터 대시보드에서 CSV를 먼저 업로드하세요.")
        return
    context = None
    try:
        if page == 0 and st.button("데이터 불러오기", type="primary"):
            st.session_state["loaded13"] = dataset(file)
        info = st.session_state.get("loaded13")
        if info is None or info[2] != current_digest:
            st.info("대시보드에서 CSV를 선택하고 데이터 불러오기를 눌러주세요.")
            return
        if info:
            raw, name, checksum = info
            st.caption(f"{name}　·　원본 {len(raw):,}행 × {raw.shape[1]}열")
            if page == 0:
                dashboard(raw)
            else:
                context = preprocessing(raw, name, checksum, page)
                if context is None:
                    return
                st.session_state["last_cfg"] = context[1]
                if page in (2, 3):
                    training(context, page == 3)
    except errors as e:
        st.error(str(e))
        return
    if page in (2, 3):
        items = []
        for r in runs():
            if r["cfg"]["digest"] != current_digest:
                continue
            subset = {
                t: m for t, m in r["models"].items() if (t in CLASSES) == (page == 2)
            }
            if subset:
                items.append(dict(r, models=subset))
        if items:
            st.subheader("학습 결과")
            try:
                item = select_run(
                    items, "keep_cls_run" if page == 2 else "keep_reg_run"
                )
                show_run(item, context[1] if context else None)
                history(items)
            except errors as e:
                st.error(str(e))
