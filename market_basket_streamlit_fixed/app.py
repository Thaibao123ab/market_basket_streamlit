import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st


st.set_page_config(page_title="Market Basket Analysis với Streamlit", page_icon="🛒", layout="wide")

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "transactions.csv"
RULES_PATH = BASE_DIR / "models" / "association_rules.pkl"
ITEMSETS_PATH = BASE_DIR / "models" / "frequent_itemsets.pkl"
SUMMARY_PATH = BASE_DIR / "models" / "summary.json"

st.markdown("""
<style>
.main {background: linear-gradient(180deg, #fffdf7 0%, #ffffff 48%, #f8fbff 100%);}
.block-container {padding-top: 1.2rem; padding-bottom: 2rem;}
.hero-box {background: linear-gradient(135deg, #fff4d6 0%, #ffe7c2 45%, #ffd8cf 100%); border-radius: 24px; padding: 28px; border: 1px solid rgba(0,0,0,0.05); box-shadow: 0 10px 24px rgba(0,0,0,0.05); margin-bottom: 18px;}
.card {background: white; border-radius: 18px; padding: 18px; border: 1px solid #ececec; box-shadow: 0 4px 16px rgba(0,0,0,0.04); margin-bottom: 14px;}
.metric-card {background: white; border-radius: 18px; padding: 16px 18px; border: 1px solid #ececec; box-shadow: 0 4px 16px rgba(0,0,0,0.04);}
.product-card {background: linear-gradient(180deg, #ffffff 0%, #fff7f0 100%); border: 1px solid #f0e4d7; border-radius: 18px; padding: 16px;}
.rec-card {background: linear-gradient(180deg, #f7fbff 0%, #ffffff 100%); border: 1px solid #dceeff; border-radius: 16px; padding: 14px 16px; margin-bottom: 10px;}
.badge {display:inline-block; padding:4px 10px; border-radius:999px; background:#fff1cc; border:1px solid #ffe3a0; font-size:12px; margin-right:6px;}
.note {color:#666; font-size:14px;}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)

@st.cache_resource
def load_rules() -> pd.DataFrame:
    return joblib.load(RULES_PATH)

@st.cache_resource
def load_itemsets() -> pd.DataFrame:
    return joblib.load(ITEMSETS_PATH)

@st.cache_data
def load_summary() -> dict:
    with open(SUMMARY_PATH, "r", encoding="utf-8") as f:
        return json.load(f)

@st.cache_data
def product_frequency(df: pd.DataFrame) -> pd.DataFrame:
    freq = df["product_name"].value_counts().reset_index()
    freq.columns = ["product_name", "count"]
    return freq

@st.cache_data
def transaction_sizes(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby("transaction_id")["product_name"].count().reset_index(name="items_per_transaction")

def hero():
    st.markdown("""
    <div class="hero-box">
        <div style="font-size:40px;font-weight:800;margin-bottom:6px;">🛒 Tối ưu hóa giỏ hàng bằng Market Basket Analysis</div>
        <div style="font-size:18px;margin-bottom:12px;">
            Ứng dụng Streamlit phân tích các sản phẩm thường được mua cùng nhau để hỗ trợ bố trí kệ hàng
            và xây dựng khu vực gợi ý “Khách hàng cũng thường mua kèm” trên website bán hàng.
        </div>
        <div>
            <span class="badge">Apriori-style Rules</span>
            <span class="badge">Support</span>
            <span class="badge">Confidence</span>
            <span class="badge">Lift</span>
            <span class="badge">Cross-sell</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

def render_product_tile(title: str, emoji: str, subtitle: str, price: str):
    st.markdown(
        f"""
        <div class="product-card">
            <div style="font-size:38px;">{emoji}</div>
            <div style="font-size:20px;font-weight:700;margin-top:6px;">{title}</div>
            <div class="note" style="margin:6px 0 12px 0;">{subtitle}</div>
            <div style="font-size:18px;font-weight:700;color:#d9485f;">{price}</div>
            <div style="margin-top:12px;">
                <span class="badge">Mua nhiều</span>
                <span class="badge">Gợi ý kèm</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

def page_intro(df: pd.DataFrame, summary: dict):
    hero()
    st.title("Trang 1: Giới thiệu & Khám phá dữ liệu (EDA)")
    st.write("**Tên đề tài:** Phân tích giỏ hàng từ dữ liệu giao dịch bán lẻ nhằm đề xuất sản phẩm thường được mua cùng nhau.")
    st.write("**Họ tên SV:** Đỗ Thái Bảo")
    st.write("**MSSV:**22T1020026")
    st.write("**Giá trị thực tiễn:** Ứng dụng giúp đề xuất sản phẩm mua kèm, tối ưu bố trí kệ hàng và tăng giá trị đơn hàng trung bình.")

    c1, c2, c3, c4 = st.columns(4)
    cards = [
        ("📦 Số giao dịch", summary["so_giao_dich"], "Tổng số giao dịch mô phỏng"),
        ("🧾 Số dòng dữ liệu", summary["so_dong_du_lieu"], "Tổng số dòng trong transactions.csv"),
        ("🧺 Số sản phẩm", summary["so_san_pham_khac_nhau"], "Số mặt hàng khác nhau"),
        ("🔥 Sản phẩm nổi bật", summary["san_pham_noi_bat"], "Xuất hiện nhiều trong dữ liệu"),
    ]
    for col, (title, value, note) in zip([c1, c2, c3, c4], cards):
        with col:
            st.markdown(f'<div class="metric-card"><h4>{title}</h4><h2>{value}</h2><div class="note">{note}</div></div>', unsafe_allow_html=True)

    st.subheader("1. Dữ liệu thô")
    st.dataframe(df.head(30), use_container_width=True)

    freq = product_frequency(df).head(12)
    sizes = transaction_sizes(df)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("#### Biểu đồ 1 - Tần suất xuất hiện của sản phẩm")
        fig1, ax1 = plt.subplots(figsize=(9, 4))
        ax1.bar(freq["product_name"], freq["count"])
        ax1.set_title("Top 12 sản phẩm xuất hiện nhiều nhất")
        ax1.set_ylabel("Số lần xuất hiện")
        plt.xticks(rotation=45, ha="right")
        st.pyplot(fig1)
        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("#### Biểu đồ 2 - Phân bố số sản phẩm trong mỗi giao dịch")
        fig2, ax2 = plt.subplots(figsize=(9, 4))
        ax2.hist(sizes["items_per_transaction"], bins=10)
        ax2.set_title("Kích thước giỏ hàng")
        ax2.set_xlabel("Số sản phẩm / giao dịch")
        ax2.set_ylabel("Tần suất")
        st.pyplot(fig2)
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="card">
        <h4>Nhận xét dữ liệu</h4>
        <p>
        Dữ liệu có quy mô lớn và phân bố đa dạng giữa nhiều nhóm sản phẩm. Một số mặt hàng đồ uống, đồ ăn nhanh
        và thực phẩm tiện lợi xuất hiện nổi bật hơn, cho thấy đây là các sản phẩm có khả năng tạo thành luật kết hợp mạnh.
        </p>
    </div>
    """, unsafe_allow_html=True)

def page_model(df: pd.DataFrame, rules: pd.DataFrame):
    hero()
    st.title("Trang 2: Triển khai mô hình")
    st.write("Người dùng chọn sản phẩm để mô phỏng giao diện web gợi ý mua kèm.")

    products = sorted(df["product_name"].unique().tolist())
    emoji_map = {
        "Bia": "🍺", "Khoai tay chien": "🍟", "Lac rang": "🥜", "Xuc xich": "🌭", "Nuoc ngot": "🥤",
        "Banh quy": "🍪", "Sua": "🥛", "Ngu coc": "🥣", "Mi goi": "🍜", "Trung": "🥚", "Banh mi": "🥖",
        "Pho mai": "🧀", "Ca phe": "☕", "Duong": "🍬", "Tra sua dong chai": "🧋", "Giay an": "🧻",
        "Khan uot": "🧴", "Mi y": "🍝", "Sot ca chua": "🍅", "Thit nguoi xong khoi": "🥓", "Ga ran dong lanh": "🍗",
        "Kem": "🍨", "Socola": "🍫", "Nuoc suoi": "💧", "Bap rang": "🍿", "Bo": "🧈", "Mut dau": "🍓",
        "Sua chua": "🍶", "Snack rong bien": "🍘", "Pho xao goi san": "🥡", "Ca hop": "🐟", "Com hop": "🍱",
        "Nuoc ep cam": "🍊", "Chanh tuoi": "🍋", "Banh trang": "🥟", "Pho bo goi": "🍲", "Mi tron dong hop": "🥫",
        "Tra xanh": "🍵", "Sua hat": "🥜", "Hat dieu": "🌰", "Sua tuoi": "🥛", "Banh flan": "🍮", "Nuoc tang luc": "⚡",
        "Muc rim": "🦑", "Ca vien chien": "🍢", "Rong nho": "🌿", "Mat ong": "🍯", "Chao an lien": "🥣"
    }
    top_freq = product_frequency(df).set_index("product_name")["count"].to_dict()

    selected = st.selectbox("Chọn sản phẩm chính", products)
    st.caption("Widget sử dụng: st.selectbox để người dùng tương tác trực tiếp với ứng dụng.")

    left, right = st.columns([1, 1.15])

    with left:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        render_product_tile(selected, emoji_map.get(selected, "🛒"), "Sản phẩm đang được khách hàng xem trên website.", f"{25000 + (top_freq.get(selected, 1) * 40):,} đ".replace(",", "."))
        st.markdown("""
        <div style="margin-top:16px;">
            <button style="padding:10px 16px;border:none;border-radius:10px;background:#ff4b4b;color:white;font-weight:700;">Thêm vào giỏ hàng</button>
            <button style="padding:10px 16px;margin-left:8px;border:1px solid #ddd;border-radius:10px;background:white;">Mua ngay</button>
        </div>
        """, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with right:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("#### Kết quả gợi ý mua kèm")
        matched = pd.DataFrame()
        if not rules.empty:
            matched = rules[rules["antecedents"].apply(lambda x: selected in x)].copy()
            if matched.empty:
                matched = rules[rules["consequents"].apply(lambda x: selected in x)].copy()
                if not matched.empty:
                    matched["goi_y"] = matched["antecedents_str"]
            else:
                matched["goi_y"] = matched["consequents_str"]

        if matched.empty:
            st.warning("Chưa tìm thấy gợi ý mua kèm phù hợp cho sản phẩm này.")
        else:
            recs = matched[["goi_y", "confidence", "lift", "support"]].drop_duplicates().head(6)
            top_rec = recs.iloc[0]
            st.success(f"Gợi ý nổi bật nhất: **{top_rec['goi_y']}**")
            st.info(f"Độ tin cậy / xác suất gợi ý: **{top_rec['confidence']:.2%}**")
            for _, row in recs.iterrows():
                st.markdown(
                    f"""
                    <div class="rec-card">
                        <div style="font-weight:700;font-size:18px;">{row['goi_y']}</div>
                        <div class="note" style="margin-top:4px;">
                            Confidence: <b>{row['confidence']:.2f}</b> |
                            Lift: <b>{row['lift']:.2f}</b> |
                            Support: <b>{row['support']:.2f}</b>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
        st.markdown('</div>', unsafe_allow_html=True)

def page_evaluation(rules: pd.DataFrame, itemsets: pd.DataFrame, summary: dict):
    hero()
    st.title("Trang 3: Đánh giá & Hiệu năng (Evaluation)")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("Số luật kết hợp", summary["so_luat_ket_hop"])
    with c2:
        st.metric("Average Confidence", f"{summary['avg_confidence']:.4f}")
    with c3:
        st.metric("Average Lift", f"{summary['avg_lift']:.4f}")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("#### Chỉ số đo lường")
        st.write("- **Support**: mức độ xuất hiện của tập sản phẩm trong toàn bộ giao dịch.\n- **Confidence**: xác suất xảy ra của sản phẩm B khi khách đã mua A.\n- **Lift**: mức độ liên kết thực sự giữa A và B, lớn hơn 1 cho thấy mối quan hệ tích cực.")
        st.markdown('</div>', unsafe_allow_html=True)
    with col2:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("#### Frequent Itemsets")
        fi = itemsets.copy()
        if fi.empty:
            st.warning("Không có frequent itemset.")
        else:
            fi["itemsets"] = fi["itemsets"].apply(lambda x: ", ".join(sorted(list(x))))
            st.dataframe(fi.sort_values("support", ascending=False).head(12), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("#### Biểu đồ kỹ thuật - Top luật theo Lift")
    if rules.empty:
        st.warning("Không có luật kết hợp để hiển thị.")
    else:
        top_rules = rules.head(10)
        fig, ax = plt.subplots(figsize=(12, 4))
        labels = [f"{a} → {b}" for a, b in zip(top_rules["antecedents_str"], top_rules["consequents_str"])]
        ax.bar(labels, top_rules["lift"])
        ax.set_title("Top 10 luật kết hợp theo Lift")
        ax.set_ylabel("Lift")
        plt.xticks(rotation=45, ha="right")
        st.pyplot(fig)
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="card">
        <h4>Phân tích sai số & hướng cải thiện</h4>
        <p>
        Các gợi ý có thể chưa tối ưu ở nhóm sản phẩm xuất hiện hiếm hoặc dữ liệu chưa đủ đa dạng.
        Nếu ngưỡng support/confidence quá thấp, hệ thống có thể tạo ra luật nhiễu; nếu quá cao, có thể bỏ sót gợi ý tiềm năng.
        </p>
    </div>
    """, unsafe_allow_html=True)

def main():
    df = load_data()
    rules = load_rules()
    itemsets = load_itemsets()
    summary = load_summary()

    st.sidebar.title("🧭 Menu điều hướng")
    page = st.sidebar.radio("Chọn trang", ["1. Giới thiệu & EDA", "2. Triển khai mô hình", "3. Đánh giá & Hiệu năng"])

    if page == "1. Giới thiệu & EDA":
        page_intro(df, summary)
    elif page == "2. Triển khai mô hình":
        page_model(df, rules)
    else:
        page_evaluation(rules, itemsets, summary)

if __name__ == "__main__":
    main()
