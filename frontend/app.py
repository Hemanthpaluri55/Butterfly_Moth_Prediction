import base64
from datetime import datetime
from html import escape
from io import BytesIO

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

from predictor import MODEL_CONFIG, predict_image

DISPLAY_NAMES = {
    "CNN-RNN": "RNN",
    "CNN-LSTM": "LSTM",
    "CNN-GRU": "GRU",
}

st.set_page_config(
    page_title="Butterfly & Moth | Species Intelligence",
    page_icon="🦋",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------ THEME ------------------------------
st.markdown(r"""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
:root {
 --bg:#080e18; --panel:#101b29; --panel2:#142334; --line:#26394a;
 --text:#edf5f2; --muted:#91a5ad; --mint:#83e0c1; --lime:#c7ed9c;
 --blue:#8ab8e8; --gold:#e8c58b;
}
html,body,[class*="css"] {font-family:'DM Sans',sans-serif;}
.stApp {background:radial-gradient(ellipse at 88% 0%,rgba(58,125,111,.15),transparent 32%),
 radial-gradient(ellipse at 0% 35%,rgba(63,105,142,.12),transparent 30%),var(--bg);color:var(--text);}
[data-testid="stHeader"]{background:transparent;}
[data-testid="stSidebar"]{background:#0b1521;border-right:1px solid var(--line);}
[data-testid="stSidebar"] > div:first-child{padding-top:1.4rem;}
.block-container{max-width:1500px;padding-top:2rem;padding-bottom:4rem;}
h1,h2,h3,h4{font-family:'Manrope',sans-serif!important;color:var(--text)!important;letter-spacing:-.5px;}
p, label, .stMarkdown{color:#c3d0d1;}
.brand{font-family:'Manrope';font-size:21px;font-weight:800;line-height:1.15;color:#f4fbf7;}
.brand em{font-style:normal;color:var(--mint);}
.brand-sub{font-size:9px;letter-spacing:2.4px;color:#789096;font-weight:700;margin-top:8px;}
.nav-kicker,.eyebrow{font-size:10px;letter-spacing:2.2px;font-weight:800;color:var(--mint);}
.page-title{font-family:'Manrope';font-size:36px;font-weight:800;letter-spacing:-1.5px;color:#f1f7f4;margin:4px 0;}
.page-sub{color:var(--muted);font-size:14px;margin-bottom:24px;max-width:760px;line-height:1.7;}
.hero{position:relative;overflow:hidden;border:1px solid #35534e;border-radius:25px;
 background:linear-gradient(112deg,rgba(19,48,48,.98),rgba(17,38,53,.96) 58%,rgba(30,48,47,.95));
 padding:38px 40px;margin-bottom:28px;min-height:240px;}
.hero:after{content:'✦';position:absolute;right:8%;top:4%;font-size:160px;color:rgba(131,224,193,.09);}
.hero-title{font-family:'Manrope';font-size:clamp(32px,4vw,52px);font-weight:800;line-height:1.08;max-width:700px;color:#f4faf7;margin:12px 0;}
.hero-copy{max-width:650px;color:#b7cbca;line-height:1.8;font-size:14px;}
.hero-tag{display:inline-block;border:1px solid #52786c;color:#b4ead6;border-radius:30px;padding:6px 11px;font-size:10px;letter-spacing:1.3px;font-weight:700;}
.stat-card,.surface{background:linear-gradient(145deg,#132232,#0f1a27);border:1px solid var(--line);border-radius:18px;padding:20px;height:100%;}
.stat-label{font-size:9px;letter-spacing:1.8px;color:#8fa8aa;font-weight:800;}
.stat-value{font-family:'Manrope';font-size:29px;font-weight:800;color:#f2f8f5;margin-top:8px;}
.stat-note{font-size:11px;color:#81999c;margin-top:4px;}
.section-title{font-family:'Manrope';font-size:20px;font-weight:800;color:#eff8f4;margin:22px 0 5px;}
.section-copy{font-size:12px;color:#91a5ad;margin-bottom:15px;}
.result-card{background:linear-gradient(130deg,#153c39,#122b37);border:1px solid #37695e;border-radius:20px;padding:24px;}
.result-name{font-family:'Manrope';font-size:30px;font-weight:800;color:#a7f0d2;line-height:1.2;margin:8px 0;}
.result-kicker{font-size:9px;letter-spacing:2px;color:#a1cfc0;font-weight:800;}
.pill{display:inline-block;background:#1d3540;border:1px solid #3b5c62;border-radius:30px;padding:6px 10px;color:#b9d9d2;font-size:10px;font-weight:700;}
.tip{border-left:3px solid var(--mint);background:#12252b;padding:13px 16px;border-radius:4px;color:#b7cfca;font-size:12px;}
.small-muted{color:#81969c;font-size:11px;}
div[data-testid="stMetric"]{background:#132232;border:1px solid var(--line);border-radius:15px;padding:15px;}
div[data-testid="stMetric"] label{color:#91a7aa!important;}
div[data-testid="stMetric"] [data-testid="stMetricValue"]{font-family:'Manrope';color:#f2f8f5;}
.stButton>button,.stDownloadButton>button{border-radius:11px;border:1px solid #47776c;background:linear-gradient(100deg,#246b5c,#285b68);color:white;font-weight:700;min-height:43px;transition:.2s;}
.stButton>button:hover,.stDownloadButton>button:hover{border-color:var(--mint);color:white;transform:translateY(-1px);}
div[data-baseweb="select"]>div{background:#142536;border-color:#354b5a;border-radius:10px;}
[data-testid="stFileUploader"]{background:#122333;border:1px dashed #54766f;border-radius:16px;padding:12px;}
[data-testid="stFileUploader"] *{color:#dce9e4;}
.stProgress>div>div>div>div{background:linear-gradient(90deg,#5bb99b,#c7ed9c);}
hr{border-color:#263a48;}
footer{visibility:hidden;}
[data-testid="stRadio"] label{color:#d2dfdb!important;}
</style>
""", unsafe_allow_html=True)

if "history" not in st.session_state:
    st.session_state.history = []
if "page" not in st.session_state:
    st.session_state.page = "Overview"
if "prediction" not in st.session_state:
    st.session_state.prediction = None


def go(page):
    st.session_state.page = page


def header(kicker, title, subtitle):
    st.markdown(
        f'<div class="eyebrow">{escape(kicker)}</div>'
        f'<div class="page-title">{escape(title)}</div>'
        f'<div class="page-sub">{escape(subtitle)}</div>',
        unsafe_allow_html=True,
    )


def stat(label, value, note):
    st.markdown(
        f'<div class="stat-card"><div class="stat-label">{escape(label)}</div>'
        f'<div class="stat-value">{value}</div><div class="stat-note">{escape(note)}</div></div>',
        unsafe_allow_html=True,
    )


def chart_layout(fig, height=360):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="DM Sans", color="#c7d6d3"),
        margin=dict(l=12, r=20, t=45, b=15),
        height=height,
        hoverlabel=dict(bgcolor="#142536", font_color="#eff8f4"),
    )
    fig.update_xaxes(gridcolor="#263b49", zerolinecolor="#263b49")
    fig.update_yaxes(gridcolor="#263b49", zerolinecolor="#263b49")
    return fig


# ------------------------------ SIDEBAR ------------------------------
with st.sidebar:
    st.markdown('<div class="brand">WING<span style="color:#83e0c1">SCOPE</span> 🦋</div>'
                '<div class="brand-sub">BUTTERFLY & MOTH INTELLIGENCE</div>', unsafe_allow_html=True)
    st.divider()
    st.markdown('<div class="nav-kicker">WORKSPACE</div>', unsafe_allow_html=True)
    st.radio(
        "Navigate",
        ["Overview", "Recognition Studio", "Model Analytics", "Prediction History", "About"],
        key="page",
        label_visibility="collapsed",
    )
    st.divider()
    st.markdown('<div class="nav-kicker">SYSTEM</div>', unsafe_allow_html=True)
    st.markdown('<span class="pill">PYTORCH</span> <span class="pill">CPU INFERENCE</span>', unsafe_allow_html=True)
    st.caption("100 species · 7 evaluated / available architectures")
    st.caption("Version 4.0 · Local application")


# ------------------------------ OVERVIEW ------------------------------
if st.session_state.page == "Overview":
    st.markdown(
        '<div class="hero"><span class="hero-tag">DEEP LEARNING · COMPUTER VISION</span>'
        '<div class="hero-title">A closer look at the<br>beauty of every wing.</div>'
        '<div class="hero-copy">Identify butterfly and moth species from photographs using a collection '
        'of deep learning architectures. Explore predictions, compare model performance and discover '
        'the intelligence behind each result.</div></div>',
        unsafe_allow_html=True,
    )
    header("PROJECT OVERVIEW", "Species intelligence, at a glance",
           "A unified workspace for image recognition and model evaluation.")
    cols = st.columns(4)
    with cols[0]: stat("SPECIES CLASSES", "100", "Butterfly and moth categories")
    with cols[1]: stat("TOTAL IMAGES", "13,594", "Across all dataset splits")
    with cols[2]: stat("BEST TEST ACCURACY", "96.40%", "ResNet18 · 482 / 500 correct")
    with cols[3]: stat("ARCHITECTURES", "7", "Evaluated models")
    st.markdown('<div class="section-title">Explore the workspace</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-copy">Move from image identification to model-level insights.</div>', unsafe_allow_html=True)
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown('<div class="surface"><span class="eyebrow">01 / IDENTIFY</span><h3>Recognition Studio</h3>'
                    '<p class="small-muted">Upload an image, choose an architecture and inspect its top predictions.</p></div>',
                    unsafe_allow_html=True)
        st.button("Open Recognition Studio  →", use_container_width=True, on_click=go, args=("Recognition Studio",))
    with right:
        st.markdown('<div class="surface"><span class="eyebrow">02 / COMPARE</span><h3>Model Analytics</h3>'
                    '<p class="small-muted">Compare test accuracy, precision, recall and macro F1 across models.</p></div>',
                    unsafe_allow_html=True)
        st.button("Explore Model Analytics  →", use_container_width=True, on_click=go, args=("Model Analytics",))
    st.markdown('<div class="tip">Evaluation note: the validation and test splits contain 500 images each '
                '(five images per species). Interpret class-level scores cautiously.</div>', unsafe_allow_html=True)


# ------------------------------ RECOGNITION ------------------------------
elif st.session_state.page == "Recognition Studio":
    header("IMAGE CLASSIFICATION", "Recognition Studio",
           "Give the model a photograph. Explore the species it thinks it sees.")
    left, right = st.columns([1.05, 0.95], gap="large")
    with left:
        st.markdown('<div class="section-title">01 · Image input</div>', unsafe_allow_html=True)
        uploaded = st.file_uploader("Choose a butterfly or moth image", type=["jpg", "jpeg", "png"], key="image_upload")
        image = None
        image_signature = None
        if uploaded:
            raw = uploaded.getvalue()
            image_signature = str(hash(raw))
            image = Image.open(BytesIO(raw)).convert("RGB")
            st.image(image, use_container_width=True, caption=uploaded.name)
        else:
            st.markdown('<div class="surface"><h3>🖼️ Your image will appear here</h3>'
                        '<p class="small-muted">Use a clear, well-lit image with the insect visible. '
                        'JPG, JPEG and PNG are supported.</p></div>', unsafe_allow_html=True)
    with right:
        st.markdown('<div class="section-title">02 · Model configuration</div>', unsafe_allow_html=True)
        model_names = ["ResNet18", "EfficientNet-B0", "CNN-LSTM", "CNN-GRU", "CNN-RNN", "CNN", "Improved MLP", "Basic MLP"]
        selected = st.selectbox("Select architecture", model_names, index=0, format_func=lambda name: DISPLAY_NAMES.get(name, name))
        config = MODEL_CONFIG[selected]
        accuracy = "Not evaluated" if config["accuracy"] is None else f'{config["accuracy"]:.2f}% test accuracy'
        st.markdown(f'<div class="surface"><span class="eyebrow">SELECTED ARCHITECTURE</span>'
                    f'<h3>{escape(DISPLAY_NAMES.get(selected, selected))}</h3><span class="pill">{escape(config["family"])}</span>'
                    f'<p class="small-muted" style="margin-top:14px">{accuracy}</p>'
                    f'<p class="small-muted">Input resolution: {config["image_size"]} × {config["image_size"]}</p></div>',
                    unsafe_allow_html=True)
        st.caption("Only the selected model is loaded for inference to reduce CPU memory usage.")
        run = st.button("✦  Analyze image", use_container_width=True, disabled=image is None)
        if st.button("Clear result", use_container_width=True):
            st.session_state.prediction = None
            st.rerun()
        if run and image is not None:
            try:
                with st.spinner(f"Loading {DISPLAY_NAMES.get(selected, selected)} and analyzing the image on CPU..."):
                    result = predict_image(image, selected)
                st.session_state.prediction = {
                    "signature": image_signature, "model": selected, "result": result,
                }
                st.session_state.history.append({
                    "Time": datetime.now().strftime("%d %b %Y, %H:%M:%S"),
                    "Model": DISPLAY_NAMES.get(selected, selected), "Predicted species": result["prediction"],
                    "Confidence (%)": round(result["confidence"], 2),
                    "Image": uploaded.name,
                })
            except Exception as exc:
                st.error("Prediction could not be completed.")
                st.exception(exc)

    saved = st.session_state.prediction
    if saved and image is not None and saved["signature"] == image_signature and saved["model"] == selected:
        result = saved["result"]
        st.divider()
        header("ANALYSIS COMPLETE", "The model's leading prediction",
               "The confidence score is a model probability, not a guarantee of correctness.")
        a, b = st.columns([1.15, 0.85], gap="large")
        with a:
            st.markdown(f'<div class="result-card"><div class="result-kicker">PREDICTED SPECIES</div>'
                        f'<div class="result-name">🦋 {escape(result["prediction"])}</div>'
                        f'<span class="pill">{escape(DISPLAY_NAMES.get(selected, selected))}</span></div>', unsafe_allow_html=True)
        with b:
            st.metric("Prediction confidence", f'{result["confidence"]:.2f}%')
            st.progress(max(0.0, min(1.0, result["confidence"] / 100)))
            st.caption("Softmax probability for the highest-scoring class.")
        st.markdown('<div class="section-title">Top five candidate species</div>', unsafe_allow_html=True)
        top = pd.DataFrame(result["top_predictions"])
        fig = px.bar(top.sort_values("confidence"), x="confidence", y="species", orientation="h",
                     text="confidence", color="confidence", color_continuous_scale=["#376d69", "#a8e7c8"])
        fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside", cliponaxis=False)
        fig.update_layout(coloraxis_showscale=False, xaxis_title="Model confidence (%)", yaxis_title="",
                          xaxis_range=[0, min(115, max(100, float(top["confidence"].max()) * 1.18))])
        st.plotly_chart(chart_layout(fig, 320), use_container_width=True, config={"displayModeBar": False})
        with st.expander("View prediction values"):
            st.dataframe(top.style.format({"confidence": "{:.2f}%"}), use_container_width=True, hide_index=True)


# ------------------------------ ANALYTICS ------------------------------
elif st.session_state.page == "Model Analytics":
    header("MODEL PERFORMANCE", "Seven architectures. One comparison.",
           "Test-set metrics from the completed evaluation runs. Basic MLP is excluded because it has not been evaluated.")
    names = ["ResNet18", "EfficientNet-B0", "CNN-LSTM", "CNN-GRU", "CNN-RNN", "CNN", "Improved MLP"]
    rows = []
    for name in names:
        c = MODEL_CONFIG[name]
        rows.append({"Model": DISPLAY_NAMES.get(name, name), "Test accuracy": c["accuracy"], "Precision": c["precision"],
                     "Recall": c["recall"], "Macro F1": c["f1"], "Architecture": c["family"]})
    df = pd.DataFrame(rows)
    best = df.iloc[0]
    cols = st.columns(4)
    with cols[0]: stat("TOP MODEL", "ResNet18", "Highest measured test accuracy")
    with cols[1]: stat("TEST ACCURACY", "96.40%", "482 correct predictions / 500")
    with cols[2]: stat("CLOSEST MODEL", "EfficientNet", "96.00% test accuracy")
    with cols[3]: stat("TEST SET", "500", "5 images per species")
    st.markdown('<div class="section-title">Test accuracy leaderboard</div>', unsafe_allow_html=True)
    acc_fig = px.bar(df.sort_values("Test accuracy"), x="Test accuracy", y="Model", orientation="h",
                     text="Test accuracy", color="Test accuracy",
                     color_continuous_scale=["#416d70", "#a8e7c8"])
    acc_fig.update_traces(texttemplate="%{text:.2f}%", textposition="outside", cliponaxis=False)
    acc_fig.update_layout(coloraxis_showscale=False, xaxis_title="Test accuracy (%)", yaxis_title="",
                          xaxis_range=[0, 112])
    st.plotly_chart(chart_layout(acc_fig, 390), use_container_width=True, config={"displayModeBar": False})
    st.markdown('<div class="section-title">Metric comparison</div>', unsafe_allow_html=True)
    metric_choice = st.selectbox("Choose evaluation metric", ["Precision", "Recall", "Macro F1"])
    metric_fig = px.bar(df.sort_values(metric_choice), x=metric_choice, y="Model", orientation="h",
                        text=metric_choice, color=metric_choice,
                        color_continuous_scale=["#416d70", "#a8e7c8"])
    metric_fig.update_traces(texttemplate="%{text:.3f}", textposition="outside", cliponaxis=False)
    metric_fig.update_layout(coloraxis_showscale=False, xaxis_title=metric_choice, yaxis_title="",
                             xaxis_range=[0, 1.12])
    st.plotly_chart(chart_layout(metric_fig, 370), use_container_width=True, config={"displayModeBar": False})
    st.markdown('<div class="section-title">Full evaluation table</div>', unsafe_allow_html=True)
    st.dataframe(df.style.format({"Test accuracy": "{:.2f}%", "Precision": "{:.4f}",
                                  "Recall": "{:.4f}", "Macro F1": "{:.4f}"}),
                 use_container_width=True, hide_index=True)
    st.download_button("Download model comparison CSV", df.to_csv(index=False).encode("utf-8"),
                       "model_comparison.csv", "text/csv")
    st.markdown('<div class="tip">ResNet18 leads EfficientNet-B0 by only 0.40 percentage points '
                '(two images out of 500). This small difference should not be treated as decisive. '
                'Each species has only five test images, so class-level metrics are sensitive to individual predictions.</div>',
                unsafe_allow_html=True)


# ------------------------------ HISTORY ------------------------------
elif st.session_state.page == "Prediction History":
    header("SESSION ACTIVITY", "Your prediction journal",
           "A local session log of the images analyzed in this run of the application.")
    history = st.session_state.history
    if history:
        df = pd.DataFrame(history)
        c1, c2, c3 = st.columns(3)
        c1.metric("Predictions made", len(df))
        c2.metric("Models used", df["Model"].nunique())
        c3.metric("Latest prediction", df.iloc[-1]["Predicted species"])
        st.markdown('<div class="section-title">Recent activity</div>', unsafe_allow_html=True)
        st.dataframe(df.iloc[::-1], use_container_width=True, hide_index=True)
        st.download_button("Export prediction history", df.to_csv(index=False).encode("utf-8"),
                           "butterfly_moth_prediction_history.csv", "text/csv")
        if st.button("Clear session history"):
            st.session_state.history = []
            st.rerun()
        st.caption("History is stored in Streamlit session state and is cleared when the session resets.")
    else:
        st.markdown('<div class="surface"><h3>No predictions recorded yet</h3>'
                    '<p class="small-muted">Your recognition activity will appear here after your first analysis.</p></div>',
                    unsafe_allow_html=True)
        st.button("Go to Recognition Studio →", on_click=go, args=("Recognition Studio",))


# ------------------------------ ABOUT ------------------------------
elif st.session_state.page == "About":
    header("THE PROJECT", "Butterfly & Moth Species Recognition",
           "A computer-vision project exploring image classification across 100 butterfly and moth species.")
    st.markdown('<div class="hero"><span class="hero-tag">VERSION 4.0 · PYTORCH</span>'
                '<div class="hero-title">Understanding nature through AI.</div>'
                '<div class="hero-copy">The system combines image preprocessing, deep learning model training, '
                'quantitative evaluation and an interactive image-recognition interface.</div></div>',
                unsafe_allow_html=True)
    a, b, c = st.columns(3)
    a.metric("Training images", "12,594")
    b.metric("Validation images", "500")
    c.metric("Test images", "500")
    st.markdown('<div class="section-title">Implemented architectures</div>', unsafe_allow_html=True)
    arch = pd.DataFrame([
        ("MLP", "Baseline fully connected network"),
        ("Improved MLP", "Enhanced fully connected network"),
        ("CNN", "Convolutional neural network"),
        ("ResNet18", "Residual transfer-learning model"),
        ("EfficientNet-B0", "Efficient convolutional transfer-learning model"),
        ("RNN", "CNN feature extractor with recurrent sequence model"),
        ("LSTM", "CNN feature extractor with LSTM sequence model"),
        ("GRU", "CNN feature extractor with GRU sequence model"),
    ], columns=["Architecture", "Description"])
    st.dataframe(arch, use_container_width=True, hide_index=True)
    st.markdown('<div class="section-title">Technology</div>', unsafe_allow_html=True)
    tech = st.columns(4)
    tech[0].metric("Deep learning", "PyTorch")
    tech[1].metric("Interface", "Streamlit")
    tech[2].metric("Image tools", "Torchvision")
    tech[3].metric("Visualization", "Plotly")
    st.markdown('<div class="tip">The CNN-RNN, CNN-LSTM and CNN-GRU models are hybrid CNN-recurrent architectures, '
                'not standalone recurrent networks.</div>', unsafe_allow_html=True)

st.divider()
st.markdown('<div style="text-align:center;color:#82999b;font-size:10px;letter-spacing:1.5px">'
            '🦋  BUTTERFLY & MOTH SPECIES RECOGNITION  ·  POWERED BY PYTORCH  ·  VERSION 4.0</div>',
            unsafe_allow_html=True)
