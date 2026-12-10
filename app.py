import io
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from image_processing import enhance, quality_metrics

METHODS = ["Adaptive Contrast", "Automatic Gamma", "Illumination Correction", "Noise Reduction", "Detail Sharpening"]

st.set_page_config(page_title="ImageIQ", page_icon="◈", layout="wide")

st.markdown("""
<style>
.stApp{background:#f3f6fb;color:#17243b}
[data-testid="stSidebar"]{background:#101a30}
[data-testid="stSidebar"] label,[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span{color:#fff!important}
[data-testid="stSidebar"] [data-baseweb="select"]>div{background:#263650!important}
[data-testid="stSidebar"] [data-baseweb="select"] div,
[data-testid="stSidebar"] [data-baseweb="select"] span{color:white!important;-webkit-text-fill-color:white!important}
[data-testid="stSidebar"] [role="option"]{background:white!important;color:#17243b!important}
[data-testid="stSidebar"] [role="option"]:hover{background:#dce8ff!important;color:#10264b!important}
.hero{padding:38px;border-radius:22px;color:white;background:linear-gradient(115deg,#10213e,#245c73,#5366ce)}
.hero h1{color:white;font-size:44px}.hero p{color:#e7efff}
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## ◈ ImageIQ")
    st.caption("INTELLIGENT IMAGE WORKBENCH")
    mode = st.radio("WORKSPACE", ["Algorithm Comparison", "Focused Enhancement", "Quality Analysis"])
    method = st.selectbox("ENHANCEMENT METHOD", METHODS)

st.markdown('<div class="hero"><h1>ImageIQ</h1><p>Intelligent Image Enhancement & Quality Analysis</p></div>', unsafe_allow_html=True)
upload = st.file_uploader("Upload source image", type=["png","jpg","jpeg","bmp","tiff"])

if upload:
    try:
        original = np.array(Image.open(io.BytesIO(upload.getvalue())).convert("RGB"))
        baseline = quality_metrics(original)

        if mode == "Quality Analysis":
            cols = st.columns(4)
            for col, (key, value) in zip(cols, baseline.items()):
                col.metric(key, f"{value:.2f}")
            st.caption("Statistical descriptors, not ground-truth perceptual quality scores.")
            fig, ax = plt.subplots()
            ax.hist(np.array(Image.fromarray(original).convert("L")).ravel(), bins=256)
            ax.set_title("Luminance histogram")
            st.pyplot(fig)
            plt.close(fig)
            st.image(original, width="stretch")

        elif mode == "Focused Enhancement":
            result = enhance(original, method)
            a, b = st.columns(2)
            a.image(original, caption="Original", width="stretch")
            b.image(result, caption=method, width="stretch")
            after = quality_metrics(result)
            rows = [{"Metric":k, "Original":baseline[k], "Enhanced":after[k], "Change":after[k]-baseline[k]} for k in baseline]
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
            buf = io.BytesIO()
            Image.fromarray(result).save(buf, format="PNG")
            st.download_button("Download enhanced image", buf.getvalue(), "imageiq_enhanced.png")

        else:
            st.subheader("Five-algorithm benchmark")
            st.image(original, caption="Original", width="stretch")
            results = {}
            cols = st.columns(2)
            for i, name in enumerate(METHODS):
                result = enhance(original, name)
                results[name] = result
                with cols[i % 2]:
                    st.markdown("**" + name + "**")
                    st.image(result, width="stretch")
            rows = [{"Method":"Original", **baseline}]
            rows += [{"Method":k, **quality_metrics(v)} for k,v in results.items()]
            st.subheader("Quality metrics benchmark")
            st.dataframe(pd.DataFrame(rows).set_index("Method").round(3), width="stretch")
            choice = st.selectbox("Download enhancement", METHODS)
            buf = io.BytesIO()
            Image.fromarray(results[choice]).save(buf, format="PNG")
            st.download_button("Download selected result", buf.getvalue(), "imageiq_result.png")

        st.divider()
        st.caption("IMAGEIQ · COMPUTER VISION · QUALITY ANALYTICS · OPENCV")
    except Exception as e:
        st.error(f"Processing failed: {e}")
        st.exception(e)
else:
    st.info("Upload an image to begin ImageIQ analysis.")
