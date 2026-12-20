import streamlit as st
import pandas as pd
import joblib
from io import BytesIO
from datetime import datetime
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score, f1_score

st.set_page_config(
    page_title="Divorce Prediction System",
    page_icon="💍",
    layout="wide"
)

model = joblib.load("divorce_prediction_model.pkl")

ref = pd.read_csv("/content/reference.tsv", sep="|")
questions = ref.sort_values("atribute_id")["description"].tolist()

df = pd.read_csv("/content/divorce_data.csv", sep=";")
X = df.drop("Divorce", axis=1)
y = df["Divorce"]

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred) * 100
precision = precision_score(y_test, y_pred, zero_division=0) * 100
recall = recall_score(y_test, y_pred, zero_division=0) * 100
f1 = f1_score(y_test, y_pred, zero_division=0) * 100
cm = confusion_matrix(y_test, y_pred)

st.title("💍 Divorce Prediction System")
st.caption("Educational Machine Learning Project")
st.divider()

st.subheader("📊 Project Dashboard")

c1, c2, c3 = st.columns(3)

c1.metric("Model Accuracy", f"{accuracy:.2f}%")
c2.metric("Total Questions", "54")
c3.metric("Dataset Records", len(df))
st.subheader("🧪 Model Evaluation")

e1, e2, e3 = st.columns(3)

e1.metric("Precision", f"{precision:.2f}%")
e2.metric("Recall", f"{recall:.2f}%")
e3.metric("F1-Score", f"{f1:.2f}%")

st.write("Confusion Matrix")

st.dataframe(pd.DataFrame(
    cm,
    index=["Actual No Divorce", "Actual Divorce"],
    columns=["Predicted No Divorce", "Predicted Divorce"]
))

st.divider()
st.divider()

st.subheader("📝 Answer Questionnaire")
st.info("Please answer all 54 questions.")

answers = []

progress_text = st.empty()
progress_bar = st.progress(0)

for i, question in enumerate(questions):
    answer = st.selectbox(
        f"Q{i+1}. {question}",
        [0, 1, 2, 3, 4],
        index=None,
        placeholder="Select your answer",
        format_func=lambda x: {
            0: "0 - Never",
            1: "1 - Seldom",
            2: "2 - Average",
            3: "3 - Frequently",
            4: "4 - Always"
        }[x],
        key=f"q{i}"
    )

    answers.append(answer)

    completed = sum(
        st.session_state.get(f"q{j}") is not None
        for j in range(54)
    )

    progress_bar.progress(completed / 54)
    progress_text.write(f"Questions completed: {completed}/54")

st.divider()

if st.button("🔍 Predict Result", use_container_width=True):
    if any(answer is None for answer in answers):
        st.warning("Please answer all 54 questions first.")

    else:
        data = pd.DataFrame(
            [answers],
            columns=[f"Q{i}" for i in range(1, 55)]
        )

        prediction = model.predict(data)[0]
        probability = model.predict_proba(data)[0]

        result = "Divorce" if prediction == 1 else "No Divorce"

        st.subheader("📈 Prediction Result")

        if prediction == 1:
            st.error(f"Model Prediction: {result}")
        else:
            st.success(f"Model Prediction: {result}")

        col1, col2 = st.columns(2)

        col1.metric("No Divorce", f"{probability[0]*100:.2f}%")
        col2.metric("Divorce", f"{probability[1]*100:.2f}%")

        st.caption(
            "Probability estimates from this educational model; "
            "not a reliable assessment of a real marriage."
        )

        pdf_buffer = BytesIO()
        pdf = canvas.Canvas(pdf_buffer, pagesize=A4)

        pdf.setTitle("Divorce Prediction Report")
        pdf.setFont("Helvetica-Bold", 18)
        pdf.drawString(50, 800, "Divorce Prediction Report")

        pdf.setFont("Helvetica", 12)
        pdf.drawString(50, 765, "Educational Machine Learning Project")
        pdf.drawString(
            50, 730,
            f"Date: {datetime.now().strftime('%d-%m-%Y %H:%M')}"
        )
        pdf.drawString(50, 690, f"Model Prediction: {result}")
        pdf.drawString(
            50, 660,
            f"No Divorce: {probability[0]*100:.2f}%"
        )
        pdf.drawString(
            50, 635,
            f"Divorce: {probability[1]*100:.2f}%"
        )
        pdf.drawString(
            50, 590,
            "Educational use only. Not a reliable marriage assessment."
        )

        pdf.save()
        pdf_buffer.seek(0)

        st.download_button(
            "📄 Download PDF Report",
            data=pdf_buffer,
            file_name="Divorce_Prediction_Report.pdf",
            mime="application/pdf"
        )

st.divider()

st.subheader("ℹ️ About Project")
st.write(
    "This project uses a Random Forest Machine Learning classifier "
    "trained on a 54-question educational dataset."
)
st.write(
    "The model output is for learning and demonstration only. "
    "It must not be used to judge or make decisions about real marriages."
)
