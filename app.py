import streamlit as st
import cv2
import numpy as np
from PIL import Image
import io
import os
import time

# ──────────────────────────────────────────────
# Configuração da página
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="Detector Facial CNN",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────
# CSS personalizado – design premium
# ──────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

/* Reset e base */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* Fundo principal */
.stApp {
    background: linear-gradient(135deg, #0a0e1a 0%, #0d1530 50%, #0a1628 100%);
    min-height: 100vh;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1a3a 0%, #091228 100%) !important;
    border-right: 1px solid rgba(99, 179, 237, 0.15);
}

[data-testid="stSidebar"] * {
    color: #e2e8f0 !important;
}

/* Header hero */
.hero-header {
    text-align: center;
    padding: 2rem 1rem 1.5rem;
    background: linear-gradient(135deg, rgba(99,179,237,0.08) 0%, rgba(139,92,246,0.08) 100%);
    border-radius: 20px;
    border: 1px solid rgba(99,179,237,0.15);
    margin-bottom: 2rem;
    backdrop-filter: blur(10px);
}

.hero-title {
    font-size: 2.8rem;
    font-weight: 800;
    background: linear-gradient(135deg, #63b3ed, #a78bfa, #f472b6);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0;
    letter-spacing: -0.5px;
}

.hero-subtitle {
    color: #94a3b8;
    font-size: 1rem;
    margin-top: 0.5rem;
    font-weight: 400;
}

/* Badge CNN */
.badge-cnn {
    display: inline-block;
    background: linear-gradient(135deg, #2563eb, #7c3aed);
    color: white;
    font-size: 0.7rem;
    font-weight: 600;
    padding: 3px 10px;
    border-radius: 20px;
    letter-spacing: 1.5px;
    margin-bottom: 0.8rem;
    text-transform: uppercase;
}

/* Cards de métricas */
.metric-card {
    background: rgba(13, 26, 58, 0.8);
    border: 1px solid rgba(99,179,237,0.2);
    border-radius: 14px;
    padding: 1.2rem 1.5rem;
    text-align: center;
    backdrop-filter: blur(10px);
    transition: all 0.3s ease;
}

.metric-card:hover {
    border-color: rgba(99,179,237,0.5);
    transform: translateY(-2px);
    box-shadow: 0 8px 25px rgba(99,179,237,0.15);
}

.metric-value {
    font-size: 2.2rem;
    font-weight: 700;
    background: linear-gradient(135deg, #63b3ed, #a78bfa);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}

.metric-label {
    color: #64748b;
    font-size: 0.78rem;
    font-weight: 500;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-top: 0.2rem;
}

/* Área de upload */
.upload-area {
    border: 2px dashed rgba(99,179,237,0.3);
    border-radius: 16px;
    padding: 2rem;
    text-align: center;
    background: rgba(13,26,58,0.4);
    transition: all 0.3s ease;
}

/* Info box */
.info-box {
    background: rgba(37, 99, 235, 0.1);
    border: 1px solid rgba(37, 99, 235, 0.3);
    border-radius: 12px;
    padding: 1rem 1.2rem;
    margin: 1rem 0;
    color: #93c5fd;
    font-size: 0.88rem;
}

.info-box strong {
    color: #60a5fa;
}

/* Success box */
.success-box {
    background: rgba(16, 185, 129, 0.1);
    border: 1px solid rgba(16, 185, 129, 0.3);
    border-radius: 12px;
    padding: 1rem 1.2rem;
    margin: 1rem 0;
    color: #6ee7b7;
    font-size: 0.88rem;
}

/* Face detection result card */
.face-result-card {
    background: linear-gradient(135deg, rgba(13,26,58,0.9), rgba(9,18,40,0.9));
    border: 1px solid rgba(139,92,246,0.25);
    border-radius: 16px;
    padding: 1.5rem;
    margin-top: 1.5rem;
    backdrop-filter: blur(10px);
}

.face-count-display {
    font-size: 3rem;
    font-weight: 800;
    background: linear-gradient(135deg, #34d399, #60a5fa);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    text-align: center;
}

/* Streamlit element overrides */
.stButton > button {
    background: linear-gradient(135deg, #2563eb, #7c3aed) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    padding: 0.6rem 2rem !important;
    font-size: 0.95rem !important;
    transition: all 0.3s ease !important;
    width: 100%;
    letter-spacing: 0.3px;
}

.stButton > button:hover {
    opacity: 0.9 !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 8px 20px rgba(99,102,241,0.4) !important;
}

.stSlider [data-testid="stSlider"] > div > div {
    background: linear-gradient(90deg, #2563eb, #7c3aed) !important;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    background: rgba(13,26,58,0.6);
    border-radius: 12px;
    padding: 4px;
    gap: 2px;
    border: 1px solid rgba(99,179,237,0.1);
}

.stTabs [data-baseweb="tab"] {
    border-radius: 8px;
    color: #64748b !important;
    font-weight: 500;
    padding: 8px 20px;
}

.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #2563eb, #7c3aed) !important;
    color: white !important;
}

/* Imagem */
.stImage img {
    border-radius: 12px;
    border: 1px solid rgba(99,179,237,0.2);
}

/* Divider */
hr {
    border: none;
    border-top: 1px solid rgba(99,179,237,0.1);
    margin: 1.5rem 0;
}

/* Sidebar section titles */
.sidebar-section {
    font-size: 0.7rem;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    color: #475569 !important;
    margin: 1.2rem 0 0.4rem;
    font-weight: 600;
}

/* Confidence bar */
.conf-bar-wrap {
    background: rgba(30,41,59,0.8);
    border-radius: 20px;
    height: 8px;
    overflow: hidden;
    margin-top: 4px;
}
.conf-bar-fill {
    height: 100%;
    border-radius: 20px;
    background: linear-gradient(90deg, #2563eb, #7c3aed, #ec4899);
}

/* Spinner override */
.stSpinner > div {
    border-top-color: #7c3aed !important;
}

/* Radio */
.stRadio label {
    color: #94a3b8 !important;
}
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────
# Funções auxiliares
# ──────────────────────────────────────────────
MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
PROTOTXT_PATH = os.path.join(MODEL_DIR, "deploy.prototxt")
CAFFEMODEL_PATH = os.path.join(MODEL_DIR, "res10_300x300_ssd_iter_140000.caffemodel")


@st.cache_resource(show_spinner=False)
def load_model():
    """Carrega o modelo CNN de detecção facial."""
    if not os.path.exists(PROTOTXT_PATH) or not os.path.exists(CAFFEMODEL_PATH):
        return None
    net = cv2.dnn.readNetFromCaffe(PROTOTXT_PATH, CAFFEMODEL_PATH)
    return net


def detect_faces(image_np: np.ndarray, net, confidence_thresh: float = 0.5):
    """
    Detecta rostos usando o modelo SSD ResNet-10 (CNN) via OpenCV DNN.
    Retorna a imagem anotada e a lista de detecções.
    """
    h, w = image_np.shape[:2]

    # Pré-processamento: blob 300x300, média subtração (média ImageNet)
    blob = cv2.dnn.blobFromImage(
        cv2.resize(image_np, (300, 300)),
        scalefactor=1.0,
        size=(300, 300),
        mean=(104.0, 177.0, 123.0),
    )
    net.setInput(blob)
    detections = net.forward()

    results = []
    img_annotated = image_np.copy()

    for i in range(detections.shape[2]):
        confidence = float(detections[0, 0, i, 2])
        if confidence < confidence_thresh:
            continue

        box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
        x1, y1, x2, y2 = box.astype(int)

        # Garante limites válidos
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)

        results.append({
            "confidence": confidence,
            "box": (x1, y1, x2, y2),
        })

        # Degrade colorido para o retângulo
        thickness = max(2, int((w + h) / 400))
        cv2.rectangle(img_annotated, (x1, y1), (x2, y2), (100, 180, 255), thickness)

        # Label de confiança
        label = f"{confidence * 100:.1f}%"
        label_y = max(y1 - 10, 20)
        font_scale = max(0.4, min(0.9, (x2 - x1) / 200))

        # Fundo do label
        (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
        cv2.rectangle(
            img_annotated,
            (x1, label_y - lh - 8),
            (x1 + lw + 8, label_y + 4),
            (37, 99, 235),
            -1,
        )
        cv2.putText(
            img_annotated,
            label,
            (x1 + 4, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    return img_annotated, results


def pil_to_cv2(pil_img: Image.Image) -> np.ndarray:
    img = pil_img.convert("RGB")
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def cv2_to_pil(cv2_img: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(cv2_img, cv2.COLOR_BGR2RGB))


def download_models():
    """Baixa os modelos se ainda não existem."""
    import urllib.request
    os.makedirs(MODEL_DIR, exist_ok=True)

    PROTOTXT_URL = (
        "https://raw.githubusercontent.com/opencv/opencv/master/"
        "samples/dnn/face_detector/deploy.prototxt"
    )
    CAFFEMODEL_URL = (
        "https://github.com/opencv/opencv_3rdparty/raw/"
        "dnn_samples_face_detector_20170830/"
        "res10_300x300_ssd_iter_140000.caffemodel"
    )

    if not os.path.exists(PROTOTXT_PATH):
        urllib.request.urlretrieve(PROTOTXT_URL, PROTOTXT_PATH)
    if not os.path.exists(CAFFEMODEL_PATH):
        urllib.request.urlretrieve(CAFFEMODEL_URL, CAFFEMODEL_PATH)


# ──────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="text-align:center; padding: 1rem 0 1.5rem;">
        <div style="font-size:2.5rem;">🎯</div>
        <div style="font-weight:700; font-size:1.1rem; color:#e2e8f0;">Detector Facial</div>
        <div style="font-size:0.75rem; color:#475569; margin-top:2px;">CNN · SSD ResNet-10</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="sidebar-section">⚙️ Parâmetros do Modelo</div>', unsafe_allow_html=True)

    confidence_threshold = st.slider(
        "Limiar de Confiança",
        min_value=0.1,
        max_value=0.99,
        value=0.50,
        step=0.01,
        help="Detecções abaixo desse valor são descartadas",
    )

    st.markdown(f"""
    <div style="font-size:0.8rem; color:#64748b; margin-top:-0.5rem; margin-bottom:1rem;">
        Confiança mínima: <span style="color:#60a5fa; font-weight:600;">{confidence_threshold*100:.0f}%</span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="sidebar-section">🖼️ Visualização</div>', unsafe_allow_html=True)

    show_stats = st.toggle("Mostrar estatísticas", value=True)
    show_confidence_list = st.toggle("Listar confiança por rosto", value=True)

    st.markdown('<div class="sidebar-section">ℹ️ Sobre o Modelo</div>', unsafe_allow_html=True)
    st.markdown("""
    <div style="font-size:0.8rem; color:#475569; line-height:1.6;">
        <b style="color:#60a5fa;">Arquitetura:</b> SSD + ResNet-10<br>
        <b style="color:#60a5fa;">Framework:</b> Caffe / OpenCV DNN<br>
        <b style="color:#60a5fa;">Entrada:</b> 300×300 px<br>
        <b style="color:#60a5fa;">Tipo:</b> CNN detector<br>
        <b style="color:#60a5fa;">Uso:</b> Frontal & perfil
    </div>
    """, unsafe_allow_html=True)


# ──────────────────────────────────────────────
# Header principal
# ──────────────────────────────────────────────
st.markdown("""
<div class="hero-header">
    <div class="badge-cnn">CNN · Deep Learning</div>
    <div class="hero-title">Detecção Facial</div>
    <div class="hero-subtitle">
        Rede Neural Convolucional para detecção de rostos em tempo real
        usando o modelo SSD ResNet-10 pré-treinado
    </div>
</div>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────
# Verificação / download do modelo
# ──────────────────────────────────────────────
models_ok = os.path.exists(PROTOTXT_PATH) and os.path.exists(CAFFEMODEL_PATH)

if not models_ok:
    st.markdown("""
    <div class="info-box">
        <strong>📥 Primeiro acesso detectado</strong><br>
        Os pesos da CNN precisam ser baixados (~1.8 MB). Clique no botão abaixo.
    </div>
    """, unsafe_allow_html=True)

    col_btn, _ = st.columns([1, 2])
    with col_btn:
        if st.button("⬇️ Baixar Modelo CNN"):
            with st.spinner("Baixando modelo SSD ResNet-10..."):
                try:
                    download_models()
                    st.success("✅ Modelo baixado com sucesso! Recarregue a página.")
                    st.rerun()
                except Exception as e:
                    st.error(f"Erro ao baixar modelo: {e}")
    st.stop()

# Carrega modelo
net = load_model()
if net is None:
    st.error("❌ Não foi possível carregar o modelo. Execute `python download_models.py` primeiro.")
    st.stop()


# ──────────────────────────────────────────────
# Abas principais
# ──────────────────────────────────────────────
tab_upload, tab_camera, tab_about = st.tabs([
    "📁  Upload de Imagem",
    "📷  Câmera ao Vivo",
    "📖  Como Funciona",
])


# ════════════════════════════════════════════
# ABA 1 – Upload de imagem
# ════════════════════════════════════════════
with tab_upload:
    st.markdown("<br>", unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Arraste uma imagem ou clique para selecionar",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        help="Formatos suportados: JPG, PNG, BMP, WEBP",
    )

    if uploaded_file is not None:
        pil_img = Image.open(uploaded_file)
        cv2_img = pil_to_cv2(pil_img)

        with st.spinner("🔍 Rodando CNN..."):
            t0 = time.time()
            annotated, detections = detect_faces(cv2_img, net, confidence_threshold)
            elapsed = (time.time() - t0) * 1000

        n_faces = len(detections)

        # Métricas
        if show_stats:
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{n_faces}</div>
                    <div class="metric-label">Rostos Detectados</div>
                </div>""", unsafe_allow_html=True)
            with c2:
                avg_conf = (
                    sum(d["confidence"] for d in detections) / n_faces * 100
                    if n_faces > 0 else 0
                )
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{avg_conf:.1f}%</div>
                    <div class="metric-label">Confiança Média</div>
                </div>""", unsafe_allow_html=True)
            with c3:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{elapsed:.0f}ms</div>
                    <div class="metric-label">Tempo de Inferência</div>
                </div>""", unsafe_allow_html=True)
            with c4:
                res_str = f"{pil_img.width}×{pil_img.height}"
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value" style="font-size:1.4rem;">{res_str}</div>
                    <div class="metric-label">Resolução (px)</div>
                </div>""", unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

        # Imagens lado a lado
        col_orig, col_det = st.columns(2)
        with col_orig:
            st.markdown("**🖼️ Imagem Original**")
            st.image(pil_img, use_container_width=True)
        with col_det:
            st.markdown("**🎯 Detecções CNN**")
            st.image(cv2_to_pil(annotated), use_container_width=True)

        # Lista de confiança por rosto
        if show_confidence_list and n_faces > 0:
            st.markdown("<hr>", unsafe_allow_html=True)
            st.markdown("**📋 Detalhes por Rosto Detectado**")
            for idx, det in enumerate(detections):
                conf_pct = det["confidence"] * 100
                x1, y1, x2, y2 = det["box"]
                w_box = x2 - x1
                h_box = y2 - y1
                st.markdown(f"""
                <div style="display:flex; align-items:center; gap:1rem;
                            background:rgba(13,26,58,0.6); border-radius:10px;
                            padding:0.8rem 1.2rem; margin-bottom:0.5rem;
                            border:1px solid rgba(99,179,237,0.1);">
                    <div style="font-size:1.4rem;">👤</div>
                    <div style="flex:1;">
                        <div style="color:#e2e8f0; font-weight:600; font-size:0.9rem;">
                            Rosto #{idx + 1}
                        </div>
                        <div style="color:#64748b; font-size:0.78rem;">
                            Posição: ({x1}, {y1}) — Tamanho: {w_box}×{h_box}px
                        </div>
                        <div class="conf-bar-wrap" style="margin-top:6px;">
                            <div class="conf-bar-fill" style="width:{conf_pct:.1f}%;"></div>
                        </div>
                    </div>
                    <div style="font-size:1.1rem; font-weight:700; color:#60a5fa;">
                        {conf_pct:.1f}%
                    </div>
                </div>
                """, unsafe_allow_html=True)
        elif n_faces == 0:
            st.markdown("""
            <div class="info-box">
                ℹ️ Nenhum rosto detectado. Tente reduzir o limiar de confiança na barra lateral
                ou use uma imagem com rostos mais visíveis.
            </div>
            """, unsafe_allow_html=True)

        # Botão de download
        st.markdown("<br>", unsafe_allow_html=True)
        result_pil = cv2_to_pil(annotated)
        buf = io.BytesIO()
        result_pil.save(buf, format="PNG")
        st.download_button(
            label="⬇️ Baixar Resultado",
            data=buf.getvalue(),
            file_name="deteccao_facial.png",
            mime="image/png",
        )

    else:
        st.markdown("""
        <div class="upload-area">
            <div style="font-size:3rem; margin-bottom:0.8rem;">🖼️</div>
            <div style="color:#94a3b8; font-size:1rem; font-weight:500;">
                Faça upload de uma imagem para começar a detecção
            </div>
            <div style="color:#475569; font-size:0.82rem; margin-top:0.5rem;">
                JPG · PNG · BMP · WEBP
            </div>
        </div>
        """, unsafe_allow_html=True)


# ════════════════════════════════════════════
# ABA 2 – Câmera ao vivo
# ════════════════════════════════════════════
with tab_camera:
    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown("""
    <div class="info-box">
        <strong>📷 Modo Câmera</strong><br>
        Tire uma foto usando a câmera do seu dispositivo e o modelo CNN detectará os rostos automaticamente.
    </div>
    """, unsafe_allow_html=True)

    cam_img = st.camera_input(
        label="Capture uma foto",
        help="Clique em 'Take Photo' para capturar",
    )

    if cam_img is not None:
        pil_cam = Image.open(cam_img)
        cv2_cam = pil_to_cv2(pil_cam)

        with st.spinner("🔍 Processando com CNN..."):
            t0 = time.time()
            annotated_cam, dets_cam = detect_faces(cv2_cam, net, confidence_threshold)
            elapsed_cam = (time.time() - t0) * 1000

        n_cam = len(dets_cam)

        # Resultado
        st.markdown(f"""
        <div class="face-result-card">
            <div class="face-count-display">{n_cam} {'rosto' if n_cam == 1 else 'rostos'}</div>
            <div style="text-align:center; color:#64748b; font-size:0.85rem; margin-top:0.3rem;">
                detectado{'s' if n_cam != 1 else ''} em {elapsed_cam:.0f}ms
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("**Original**")
            st.image(pil_cam, use_container_width=True)
        with col_b:
            st.markdown("**Detecção CNN**")
            st.image(cv2_to_pil(annotated_cam), use_container_width=True)

        # Confiança por rosto
        if show_confidence_list and n_cam > 0:
            st.markdown("<hr>", unsafe_allow_html=True)
            for idx, det in enumerate(dets_cam):
                conf_pct = det["confidence"] * 100
                x1, y1, x2, y2 = det["box"]
                st.markdown(f"""
                <div style="display:flex; align-items:center; gap:1rem;
                            background:rgba(13,26,58,0.6); border-radius:10px;
                            padding:0.8rem 1.2rem; margin-bottom:0.5rem;
                            border:1px solid rgba(99,179,237,0.1);">
                    <div style="font-size:1.2rem;">👤</div>
                    <div style="flex:1;">
                        <div style="color:#e2e8f0; font-weight:600;">Rosto #{idx + 1}</div>
                        <div class="conf-bar-wrap" style="margin-top:6px;">
                            <div class="conf-bar-fill" style="width:{conf_pct:.1f}%;"></div>
                        </div>
                    </div>
                    <div style="font-weight:700; color:#60a5fa;">{conf_pct:.1f}%</div>
                </div>
                """, unsafe_allow_html=True)


# ════════════════════════════════════════════
# ABA 3 – Como Funciona
# ════════════════════════════════════════════
with tab_about:
    st.markdown("<br>", unsafe_allow_html=True)

    col_l, col_r = st.columns([3, 2])

    with col_l:
        st.markdown("""
        ## 🧠 Arquitetura CNN

        Esta aplicação utiliza uma **Rede Neural Convolucional (CNN)** baseada na
        arquitetura **SSD (Single Shot Detector)** com um backbone **ResNet-10** treinado
        pela equipe do OpenCV.

        ### Pipeline de Detecção

        ```
        Imagem de Entrada
              │
              ▼
        Redimensionar para 300×300
              │
              ▼
        Criar Blob (normalização, subtração de média)
        Média ImageNet: [104.0, 177.0, 123.0]
              │
              ▼
        Forward Pass na CNN (SSD + ResNet-10)
              │
              ▼
        Filtrar por confiança (limiar configurável)
              │
              ▼
        Mapear caixas para coordenadas originais
              │
              ▼
        Imagem Anotada + Métricas
        ```
        """)

    with col_r:
        st.markdown("""
        ### 📊 Especificações

        | Parâmetro | Valor |
        |---|---|
        | Arquitetura | SSD ResNet-10 |
        | Framework | Caffe / OpenCV DNN |
        | Resolução entrada | 300×300 px |
        | Saída | Bounding boxes |
        | Confiança | 0–100% |
        | Precision | FP32 |

        ### 🔢 O que é CNN?

        Uma **Rede Neural Convolucional** aprende filtros
        hierárquicos que detectam:

        - 🔸 **Camadas iniciais**: bordas, gradientes
        - 🔸 **Camadas médias**: olhos, nariz, boca
        - 🔸 **Camadas finais**: rosto completo

        O modelo foi treinado com centenas de milhares
        de imagens de rostos para generalizar bem.
        """)

    st.markdown("<hr>", unsafe_allow_html=True)

    st.markdown("""
    ### ⚙️ Parâmetro: Limiar de Confiança

    O limiar de confiança controla o **equilíbrio entre sensibilidade e precisão**:

    | Limiar | Comportamento |
    |---|---|
    | **Baixo (< 30%)** | Detecta mais rostos, mas pode ter falsos positivos |
    | **Médio (50%)** | Equilíbrio recomendado para uso geral |
    | **Alto (> 80%)** | Apenas detecções muito certas — pode perder rostos |

    ### 📦 Dependências Técnicas

    - **OpenCV DNN**: Motor de inferência para redes pré-treinadas
    - **NumPy**: Manipulação de arrays e pré-processamento
    - **Pillow**: Conversão e leitura de imagens
    - **Streamlit**: Interface web interativa
    """)
