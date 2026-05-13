import re, pandas as pd, streamlit as st, matplotlib.pyplot as plt, seaborn as sns
from textblob import TextBlob
from sklearn.metrics import confusion_matrix

st.set_page_config(page_title="Sentiment Dashboard — Harsh Pandey", page_icon="💬", layout="wide")

def clean_text(t):
    t = re.sub(r"<.*?>","",str(t))
    return re.sub(r"\s+"," ",t).strip()

def classify(t):
    s = TextBlob(t).sentiment.polarity
    return "positive" if s>0.1 else ("negative" if s<-0.1 else "neutral")

@st.cache_data
def load_data():
    df = pd.read_csv("IMDB Dataset.csv").sample(2000,random_state=42).reset_index(drop=True)
    df["clean"] = df["review"].apply(clean_text)
    df["predicted"] = df["clean"].apply(classify)
    df["polarity"] = df["clean"].apply(lambda t: round(TextBlob(t).sentiment.polarity,4))
    df["subjectivity"] = df["clean"].apply(lambda t: round(TextBlob(t).sentiment.subjectivity,4))
    df["actual"] = df["sentiment"].str.lower()
    return df

with st.spinner("Analyzing 2000 reviews... ~30 seconds"):
    df = load_data()

COLORS = {"positive":"#2ecc71","negative":"#e74c3c","neutral":"#95a5a6"}
st.title("💬 Sentiment Analysis — IMDB Reviews")
st.caption("CodeAlpha Internship — Task 4 | Author: Harsh Pandey")
st.divider()

st.sidebar.header("🔍 Filters")
sent_filter = st.sidebar.multiselect("Sentiment", ["positive","negative","neutral"], default=["positive","negative","neutral"])
pol_range = st.sidebar.slider("Polarity Range", -1.0, 1.0, (-1.0,1.0), 0.1)
st.sidebar.divider()
st.sidebar.subheader("🧪 Test a Review")
user_input = st.sidebar.text_area("Type any review:", height=100)
if user_input:
    s = TextBlob(clean_text(user_input)).sentiment
    lbl = "positive" if s.polarity>0.1 else ("negative" if s.polarity<-0.1 else "neutral")
    em = "😊" if lbl=="positive" else ("😞" if lbl=="negative" else "😐")
    st.sidebar.markdown(f"**Result:** {em} `{lbl}`")
    st.sidebar.markdown(f"Polarity: `{s.polarity:.4f}` | Subjectivity: `{s.subjectivity:.4f}`")

f = df[df.predicted.isin(sent_filter) & df.polarity.between(*pol_range)]

c1,c2,c3,c4,c5 = st.columns(5)
c1.metric("💬 Reviews", len(f))
c2.metric("😊 Positive", (f.predicted=="positive").sum())
c3.metric("😞 Negative", (f.predicted=="negative").sum())
c4.metric("😐 Neutral", (f.predicted=="neutral").sum())
c5.metric("📊 Avg Polarity", f"{f.polarity.mean():.4f}")
st.divider()

col1,col2,col3 = st.columns(3)
with col1:
    st.subheader("Predicted Sentiment")
    fig,ax = plt.subplots(figsize=(5,4))
    pc = f.predicted.value_counts()
    ax.bar(pc.index, pc.values, color=[COLORS[c] for c in pc.index], edgecolor="white")
    for i,v in enumerate(pc.values): ax.text(i, v+3, str(v), ha="center", fontweight="bold")
    st.pyplot(fig)
with col2:
    st.subheader("Actual Labels")
    fig2,ax2 = plt.subplots(figsize=(5,4))
    ac = f.actual.value_counts()
    ax2.pie(ac.values, labels=ac.index, autopct="%1.1f%%", colors=[COLORS.get(c,"#ccc") for c in ac.index])
    st.pyplot(fig2)
with col3:
    st.subheader("Polarity Distribution")
    fig3,ax3 = plt.subplots(figsize=(5,4))
    ax3.hist(f.polarity, bins=40, color="steelblue", edgecolor="white")
    ax3.axvline(0.1, color="#2ecc71", linestyle="--", label="+ve")
    ax3.axvline(-0.1, color="#e74c3c", linestyle="--", label="-ve")
    ax3.legend(fontsize=8)
    st.pyplot(fig3)

st.divider()
col4,col5,col6 = st.columns(3)
with col4:
    st.subheader("Subjectivity Distribution")
    fig4,ax4 = plt.subplots(figsize=(5,4))
    ax4.hist(f.subjectivity, bins=40, color="#9b59b6", edgecolor="white")
    ax4.set_xlabel("0=Objective, 1=Subjective")
    st.pyplot(fig4)
with col5:
    st.subheader("Polarity by Sentiment")
    fig5,ax5 = plt.subplots(figsize=(5,4))
    pf = f[f.actual.isin(["positive","negative"])]
    if len(pf)>0:
        sns.boxplot(x="actual",y="polarity",data=pf,hue="actual",palette={"positive":"#2ecc71","negative":"#e74c3c"},legend=False,ax=ax5)
    st.pyplot(fig5)
with col6:
    st.subheader("Confusion Matrix")
    fig6,ax6 = plt.subplots(figsize=(5,4))
    mk = f.actual.isin(["positive","negative"])
    if mk.sum()>0:
        pa = f[mk].predicted.apply(lambda x: x if x in ["positive","negative"] else "negative")
        cm = confusion_matrix(f[mk].actual, pa, labels=["positive","negative"])
        sns.heatmap(cm,annot=True,fmt="d",cmap="Blues",xticklabels=["pos","neg"],yticklabels=["pos","neg"],ax=ax6)
        ax6.set_xlabel("Predicted"); ax6.set_ylabel("Actual")
    st.pyplot(fig6)

st.divider()
st.subheader(f"📋 Reviews ({len(f)} records)")
show = f[["clean","actual","predicted","polarity","subjectivity"]].copy()
show.columns = ["Review","Actual","Predicted","Polarity","Subjectivity"]
show["Predicted"] = show["Predicted"].apply(lambda x: "😊 positive" if x=="positive" else ("😞 negative" if x=="negative" else "😐 neutral"))
st.dataframe(show, use_container_width=True, hide_index=True)
st.caption("IMDB 50K Reviews | CodeAlpha Data Analytics Internship | Harsh Pandey")
