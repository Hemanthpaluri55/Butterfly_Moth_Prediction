
import streamlit as st
import pandas as pd
import plotly.express as px
from PIL import Image
from io import BytesIO
from datetime import datetime
from html import escape

from predictor import predict_image


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="LepidAI Studio",
    page_icon="🦋",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------------------------
# CUSTOM DESIGN SYSTEM
# --------------------------------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Outfit:wght@400;500;600;700;800&display=swap');

:root {
    --bg: #0a0f1c;
    --surface: #111a2b;
    --surface2: #172338;
    --border: #25334a;
    --text: #f1f5f9;
    --muted: #91a0b7;
    --green: #6ee7b7;
    --blue: #60a5fa;
    --purple: #a78bfa;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background:
        radial-gradient(ellipse at 80% 0%, rgba(37,99,235,.10), transparent 35%),
        radial-gradient(ellipse at 5% 20%, rgba(16,185,129,.07), transparent 30%),
        var(--bg);
    color: var(--text);
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stSidebar"] {
    background: #0e1727;
    border-right: 1px solid var(--border);
}

[data-testid="stSidebar"] > div:first-child {
    padding-top: 1.8rem;
}

h1, h2, h3, h4 {
    font-family: 'Outfit', sans-serif !important;
    color: var(--text) !important;
    letter-spacing: -.5px;
}

p, label {
    color: #c0cada;
}

.block-container {
    max-width: 1450px;
    padding-top: 2rem;
    padding-bottom: 4rem;
}

.brand {
    font-family: 'Outfit', sans-serif;
    font-size: 28px;
    font-weight: 800;
    letter-spacing: -1px;
    color: white;
}

.brand span {
    color: var(--green);
}

.sidebar-caption {
    color: #71819b;
    font-size: 10px;
    letter-spacing: 2px;
    font-weight: 700;
}

.page-eyebrow {
    color: var(--green);
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 2.5px;
    margin-bottom: 10px;
}

.page-title {
    font-family: 'Outfit', sans-serif;
    font-size: 36px;
    font-weight: 700;
    color: white;
    letter-spacing: -1px;
    line-height: 1.2;
}

.page-description {
    color: var(--muted);
    font-size: 14px;
    margin-top: 9px;
    margin-bottom: 25px;
}

.hero {
    position: relative;
    overflow: hidden;
    background: linear-gradient(115deg, #172b49 0%, #18294a 48%, #123c3a 100%);
    border: 1px solid #34516c;
    border-radius: 22px;
    padding: 38px;
    margin-bottom: 28px;
}

.hero:after {
    content: "🦋";
    position: absolute;
    right: 45px;
    top: 20px;
    font-size: 100px;
    opacity: .18;
}

.hero-kicker {
    color: #6ee7b7;
    font-size: 11px;
    letter-spacing: 2.5px;
    font-weight: 700;
}

.hero-title {
    font-family: 'Outfit', sans-serif;
    color: white;
    font-size: 37px;
    font-weight: 700;
    max-width: 620px;
    line-height: 1.2;
    margin: 14px 0;
}

.hero-description {
    color: #c2d0e2;
    font-size: 15px;
    max-width: 560px;
    line-height: 1.8;
}

.panel {
    background: linear-gradient(145deg, #141f32, #101a2a);
    border: 1px solid var(--border);
    border-radius: 17px;
    padding: 23px;
    height: 100%;
}

.panel-label {
    font-size: 10px;
    letter-spacing: 1.8px;
    color: #8394ae;
    font-weight: 700;
}

.panel-value {
    font-family: 'Outfit', sans-serif;
    font-size: 29px;
    color: white;
    font-weight: 700;
    margin-top: 9px;
}

.panel-note {
    color: #7f91aa;
    font-size: 12px;
    margin-top: 5px;
}

.section-heading {
    font-family: 'Outfit', sans-serif;
    font-size: 21px;
    font-weight: 600;
    color: #f1f5f9;
    margin: 25px 0 5px;
}

.section-subtitle {
    color: #8796ad;
    font-size: 13px;
    margin-bottom: 18px;
}

.result-panel {
    background: linear-gradient(130deg, #123b37, #14283d);
    border: 1px solid #24665b;
    border-radius: 18px;
    padding: 25px;
}

.result-species {
    font-family: 'Outfit', sans-serif;
    color: #7aefc0;
    font-size: 28px;
    font-weight: 700;
    margin-top: 9px;
    overflow-wrap: anywhere;
}

.result-label {
    color: #8ebcae;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 2px;
}

.model-chip {
    display: inline-block;
    color: #a5b4fc;
    background: #202b49;
    border: 1px solid #39466c;
    border-radius: 20px;
    padding: 6px 12px;
    font-size: 11px;
    font-weight: 600;
}

.tip {
    background: #17243a;
    border-left: 3px solid #60a5fa;
    padding: 13px 16px;
    border-radius: 5px;
    color: #b7c7dc;
    font-size: 13px;
}

div[data-testid="stMetric"] {
    background: #131e30;
    border: 1px solid #26354b;
    padding: 17px;
    border-radius: 14px;
}

div[data-testid="stMetric"] label {
    color: #8fa0b8 !important;
}

div[data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: white;
    font-family: 'Outfit', sans-serif;
}

.stButton > button {
    background: linear-gradient(100deg, #0d9488, #2563eb);
    color: white;
    border: none;
    border-radius: 10px;
    height: 46px;
    font-weight: 700;
    transition: all .2s ease;
}

.stButton > button:hover {
    border: 1px solid #7dd3fc;
    color: white;
    transform: translateY(-2px);
    box-shadow: 0 7px 20px rgba(37,99,235,.2);
}

.stDownloadButton > button {
    background: #172338;
    color: #dbeafe;
    border: 1px solid #34445c;
    border-radius: 9px;
}

div[data-baseweb="select"] > div {
    background: #172338;
    border-color: #34445c;
}

[data-testid="stFileUploader"] {
    background: #121e30;
    border: 1px dashed #455a76;
    border-radius: 14px;
    padding: 14px;
}

[data-testid="stFileUploader"] * {
    color: #dbeafe;
}

.stProgress > div > div > div > div {
    background: linear-gradient(90deg, #10b981, #60a5fa);
}

div[data-testid="stDataFrame"] {
    border: 1px solid #283950;
    border-radius: 12px;
}

hr {
    border-color: #25334a;
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "history" not in st.session_state:
    st.session_state.history = []

if "result" not in st.session_state:
    st.session_state.result = None

if "result_signature" not in st.session_state:
    st.session_state.result_signature = None


# --------------------------------------------------
# REUSABLE FUNCTIONS
# --------------------------------------------------

def page_header(kicker, title, description):
    st.markdown(f"""
    <div class="page-eyebrow">{kicker}</div>
    <div class="page-title">{title}</div>
    <div class="page-description">{description}</div>
    """, unsafe_allow_html=True)


def metric_card(label, value, note):
    st.markdown(f"""
    <div class="panel">
        <div class="panel-label">{label}</div>
        <div class="panel-value">{value}</div>
        <div class="panel-note">{note}</div>
    </div>
    """, unsafe_allow_html=True)


def make_chart(data, x, y, title, color):
    fig = px.bar(
        data,
        x=x,
        y=y,
        orientation="h",
        title=title,
        color_discrete_sequence=[color],
        text=x
    )

    fig.update_traces(
        texttemplate="%{text:.2f}%",
        textposition="outside",
        marker_line_width=0
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family="DM Sans",
            color="#cbd5e1"
        ),
        title_font=dict(size=17, color="#f1f5f9"),
        xaxis_title="Confidence (%)",
        yaxis_title="",
        xaxis=dict(
            range=[0, min(110, max(100, data[x].max() * 1.2))],
            gridcolor="#27364c"
        ),
        yaxis=dict(
            gridcolor="rgba(0,0,0,0)"
        ),
        margin=dict(l=5, r=45, t=55, b=10),
        height=310
    )

    return fig


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.markdown(
        '<div class="brand">🦋 Lepid<span>AI</span></div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sidebar-caption">SPECIES INTELLIGENCE STUDIO</div>',
        unsafe_allow_html=True
    )

    st.divider()

    st.markdown("**WORKSPACE**")

    page = st.radio(
        "Navigation",
        [
            "Overview",
            "Recognition Studio",
            "Analytics",
            "Prediction History",
            "About"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown("**MODEL STATUS**")
    st.success("All 3 model files available")

    st.markdown(
        '<span class="model-chip">PYTORCH</span> '
        '<span class="model-chip">CPU INFERENCE</span>',
        unsafe_allow_html=True
    )

    st.divider()

    st.caption("BUTTERFLY & MOTH RECOGNITION")
    st.caption("Version 1.0 · Local application")


# --------------------------------------------------
# OVERVIEW
# --------------------------------------------------

if page == "Overview":

    st.markdown("""
    <div class="hero">
        <div class="hero-kicker">WELCOME TO LEPIDAI STUDIO</div>
        <div class="hero-title">
            Every wing tells a story.
        </div>
        <div class="hero-description">
            Discover the fascinating world of butterflies and moths.
            Identify species from photographs using deep learning
            and explore model performance in one place.
        </div>
    </div>
    """, unsafe_allow_html=True)

    page_header(
        "PROJECT AT A GLANCE",
        "Your recognition workspace",
        "A snapshot of the dataset and trained models."
    )

    a, b, c = st.columns(3)

    with a:
        metric_card("SPECIES CLASSES", "100", "Unique categories")

    with b:
        metric_card("TOTAL IMAGES", "13,594", "Train, validation and test")

    with c:
        metric_card("BEST TEST ACCURACY", "62.60%", "CNN model")

    st.markdown(
        '<div class="section-heading">Explore the platform</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-subtitle">Choose where you want to begin.</div>',
        unsafe_allow_html=True
    )

    left, right = st.columns(2, gap="large")

    with left:
        st.markdown("""
        <div class="panel">
            <div class="panel-label">01 · IDENTIFICATION</div>
            <h3>Recognition Studio</h3>
            <p class="panel-note">
                Upload a photograph, select a model and identify
                a butterfly or moth species.
            </p>
        </div>
        """, unsafe_allow_html=True)

        if st.button("Open Recognition Studio →", use_container_width=True):
            st.session_state["requested_page"] = "Recognition Studio"
            st.rerun()

    with right:
        st.markdown("""
        <div class="panel">
            <div class="panel-label">02 · MODEL INSIGHTS</div>
            <h3>Analytics Dashboard</h3>
            <p class="panel-note">
                Compare model accuracy and explore the available
                evaluation results.
            </p>
        </div>
        """, unsafe_allow_html=True)

        if st.button("Explore Analytics →", use_container_width=True):
            st.session_state["requested_page"] = "Analytics"
            st.rerun()

    st.markdown(
        '<div class="tip">The CNN currently has the highest '
        'measured test accuracy among the evaluated models.</div>',
        unsafe_allow_html=True
    )


# --------------------------------------------------
# RECOGNITION STUDIO
# --------------------------------------------------

elif page == "Recognition Studio":

    page_header(
        "AI IMAGE CLASSIFICATION",
        "Recognition Studio",
        "Upload an image and let your selected deep learning model analyze it."
    )

    upload_col, settings_col = st.columns(
        [1.15, 0.85],
        gap="large"
    )

    with upload_col:

        st.markdown("### Image workspace")

        uploaded_file = st.file_uploader(
            "Drop an image or browse your computer",
            type=["jpg", "jpeg", "png"],
            key="studio_upload"
        )

        if uploaded_file:

            image_bytes = uploaded_file.getvalue()
            image_signature = str(hash(image_bytes))

            image = Image.open(
                BytesIO(image_bytes)
            ).convert("RGB")

            st.image(
                image,
                use_container_width=True
            )

            st.caption(
                f"{uploaded_file.name} · "
                f"{len(image_bytes) / 1024:.1f} KB"
            )

        else:
            image = None
            image_signature = None

            st.markdown("""
            <div class="panel">
                <h3>🖼️ Your image appears here</h3>
                <p class="panel-note">
                    Upload a clear butterfly or moth photograph.
                    JPG, JPEG and PNG are supported.
                </p>
            </div>
            """, unsafe_allow_html=True)

    with settings_col:

        st.markdown("### Model configuration")

        selected_model = st.selectbox(
            "Choose recognition model",
            [
                "CNN",
                "Improved MLP",
                "Basic MLP"
            ]
        )

        model_info = {
            "CNN": (
                "Convolutional Neural Network",
                "62.60% test accuracy"
            ),
            "Improved MLP": (
                "Improved Multi-Layer Perceptron",
                "24.20% test accuracy"
            ),
            "Basic MLP": (
                "Baseline Multi-Layer Perceptron",
                "Test accuracy not evaluated"
            )
        }

        name, accuracy = model_info[selected_model]

        st.markdown(f"""
        <div class="panel">
            <div class="panel-label">SELECTED ARCHITECTURE</div>
            <h3>{name}</h3>
            <div class="model-chip">{selected_model}</div>
            <p class="panel-note">{accuracy}</p>
        </div>
        """, unsafe_allow_html=True)

        st.write("")

        analyze = st.button(
            "✦  Analyze Image",
            use_container_width=True
        )

        if st.button("Reset Workspace", use_container_width=True):
            st.session_state.result = None
            st.session_state.result_signature = None
            st.rerun()

        if analyze:

            if image is None:
                st.warning("Upload an image before starting analysis.")

            else:
                try:
                    with st.spinner(
                        f"Running {selected_model} inference..."
                    ):
                        result = predict_image(
                            image,
                            selected_model
                        )

                    st.session_state.result = result

                    st.session_state.result_signature = (
                        image_signature,
                        selected_model
                    )

                    st.session_state.history.append({
                        "time": datetime.now().strftime("%d %b %Y, %H:%M"),
                        "model": selected_model,
                        "species": result["prediction"],
                        "confidence": result["confidence"]
                    })

                except Exception as error:
                    st.error(f"Analysis failed: {error}")

    # DISPLAY PREDICTION

    if (
        image is not None
        and st.session_state.result is not None
        and st.session_state.result_signature == (
            image_signature,
            selected_model
        )
    ):

        result = st.session_state.result

        st.divider()

        page_header(
            "ANALYSIS COMPLETE",
            "Recognition result",
            "Your model's highest-scoring species prediction."
        )

        result_col, confidence_col = st.columns(
            [1.3, 0.7],
            gap="large"
        )

        with result_col:

            safe_species = escape(result["prediction"])

            st.markdown(f"""
            <div class="result-panel">
                <div class="result-label">PREDICTED SPECIES</div>
                <div class="result-species">🦋 {safe_species}</div>
                <p class="panel-note">
                    Identified using {selected_model}
                </p>
            </div>
            """, unsafe_allow_html=True)

        with confidence_col:

            st.markdown("### Confidence")

            st.metric(
                "Model confidence",
                f'{result["confidence"]:.2f}%'
            )

            st.progress(
                min(max(result["confidence"] / 100, 0), 1)
            )

            st.caption(
                "Softmax score; not a guarantee of correctness."
            )

        st.markdown(
            '<div class="section-heading">Alternative predictions</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            '<div class="section-subtitle">Top five species ranked by model score.</div>',
            unsafe_allow_html=True
        )

        result_df = pd.DataFrame(result["top_predictions"])

        chart = make_chart(
            result_df.sort_values("confidence"),
            "confidence",
            "species",
            "Species confidence ranking",
            "#34d399"
        )

        st.plotly_chart(
            chart,
            use_container_width=True,
            config={"displayModeBar": False}
        )

        with st.expander("View numerical prediction details"):

            table = result_df.copy()

            table["confidence"] = table["confidence"].map(
                lambda value: f"{value:.2f}%"
            )

            st.dataframe(
                table,
                use_container_width=True,
                hide_index=True
            )


# --------------------------------------------------
# ANALYTICS
# --------------------------------------------------

elif page == "Analytics":

    page_header(
        "PERFORMANCE INTELLIGENCE",
        "Model Analytics",
        "Explore the measured test performance of your trained models."
    )

    a, b, c = st.columns(3)

    with a:
        metric_card("IMPROVED MLP", "24.20%", "Test accuracy")

    with b:
        metric_card("CNN", "62.60%", "Test accuracy")

    with c:
        metric_card("CNN ADVANTAGE", "+38.40", "Percentage points")

    st.markdown(
        '<div class="section-heading">Architecture comparison</div>',
        unsafe_allow_html=True
    )

    comparison = pd.DataFrame({
        "Model": ["Improved MLP", "CNN"],
        "Accuracy": [24.20, 62.60]
    })

    fig = px.bar(
        comparison,
        x="Model",
        y="Accuracy",
        text="Accuracy",
        color="Model",
        color_discrete_sequence=["#818cf8", "#34d399"]
    )

    fig.update_traces(
        texttemplate="%{text:.2f}%",
        textposition="outside"
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#dbeafe",
        showlegend=False,
        yaxis=dict(
            title="Test accuracy (%)",
            range=[0, 100],
            gridcolor="#26354b"
        ),
        xaxis=dict(title=""),
        margin=dict(l=10, r=15, t=35, b=10),
        height=350
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        config={"displayModeBar": False}
    )

    st.markdown(
        '<div class="tip">Basic MLP has not been evaluated on the '
        'test set, so it is intentionally excluded from this comparison.</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-heading">Evaluation context</div>',
        unsafe_allow_html=True
    )

    a, b, c = st.columns(3)

    a.metric("Test samples", "500")
    b.metric("Species classes", "100")
    c.metric("Images per class", "5")

    st.caption(
        "Class-level performance measures should be interpreted "
        "cautiously because each species has only five test images."
    )


# --------------------------------------------------
# PREDICTION HISTORY
# --------------------------------------------------

elif page == "Prediction History":

    page_header(
        "SESSION ACTIVITY",
        "Prediction History",
        "Review predictions made during your current application session."
    )

    history = st.session_state.history

    if history:

        history_df = pd.DataFrame(history)

        a, b = st.columns(2)

        a.metric("Predictions made", len(history))
        b.metric(
            "Most recent model",
            history[-1]["model"]
        )

        st.markdown("### Recent predictions")

        st.dataframe(
            history_df.iloc[::-1],
            use_container_width=True,
            hide_index=True
        )

        csv = history_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download prediction history",
            data=csv,
            file_name="lepidai_prediction_history.csv",
            mime="text/csv"
        )

        if st.button("Clear prediction history"):
            st.session_state.history = []
            st.rerun()

    else:

        st.markdown("""
        <div class="panel">
            <h3>No predictions yet</h3>
            <p class="panel-note">
                Your recognition activity will appear here
                after your first successful prediction.
            </p>
        </div>
        """, unsafe_allow_html=True)


# --------------------------------------------------
# ABOUT
# --------------------------------------------------

elif page == "About":

    page_header(
        "ABOUT THE PLATFORM",
        "Meet LepidAI Studio",
        "A deep learning project for butterfly and moth species recognition."
    )

    st.markdown("""
    <div class="panel">
        <div class="panel-label">PROJECT OVERVIEW</div>
        <h2>Understanding nature through AI.</h2>
        <p class="panel-note">
            LepidAI uses image classification models to identify
            butterfly and moth species from uploaded photographs.
            The application combines a PyTorch prediction pipeline
            with an interactive Streamlit interface.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Technology stack")

    a, b, c = st.columns(3)

    a.metric("Deep Learning", "PyTorch")
    b.metric("Interface", "Streamlit")
    c.metric("Computer Vision", "Torchvision")

    st.markdown("### Models developed")

    st.markdown("""
    - Basic Multi-Layer Perceptron
    - Improved Multi-Layer Perceptron
    - Convolutional Neural Network
    """)

    st.markdown("### Dataset")

    a, b, c = st.columns(3)

    a.metric("Training", "12,594")
    b.metric("Validation", "500")
    c.metric("Testing", "500")

    st.markdown("### Project pipeline")

    st.markdown("""
    <div class="panel">
        <p style="color:#6ee7b7;font-weight:700">
            DATASET
        </p>
        <p>↓</p>
        <p style="color:#60a5fa;font-weight:700">
            IMAGE PREPROCESSING
        </p>
        <p>↓</p>
        <p style="color:#a78bfa;font-weight:700">
            MODEL TRAINING
        </p>
        <p>↓</p>
        <p style="color:#fbbf24;font-weight:700">
            MODEL EVALUATION
        </p>
        <p>↓</p>
        <p style="color:#6ee7b7;font-weight:700">
            LIVE SPECIES PREDICTION
        </p>
    </div>
    """, unsafe_allow_html=True)


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.markdown(
    """
    <div style="text-align:center;padding:10px 0 20px">
        <div style="color:#6ee7b7;font-size:12px;font-weight:700">
            🦋 LEPIDAI STUDIO
        </div>
        <div style="color:#718096;font-size:11px;margin-top:5px">
            Butterfly & Moth Species Recognition ·
            Built with PyTorch and Streamlit
        </div>
    </div>
    """,
    unsafe_allow_html=True
)
