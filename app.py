import importlib

st = importlib.import_module("streamlit")
import pandas as pd
import joblib

try:
    px = importlib.import_module("plotly.express")
except ModuleNotFoundError:
    st.error("Plotly is missing. Install it with: pip install plotly")
    st.stop()

from pathlib import Path

st.set_page_config(
    page_title="Customer Churn AI",
    page_icon="📊",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #101827, #182c46);
}
h1, h2, h3, p, label {
    color: white;
}
div[data-testid="stMetric"] {
    background: #24364d;
    padding: 16px;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)

st.title("📊 Customer Churn Prediction System")
st.caption("machine learning based Retention Analytics")


# Load files
if not Path("churn_model.pkl").exists():
    st.error("Model file missing. First run: python train_model.py")
    st.stop()

if not Path("customer_churn.csv").exists():
    st.error("Please put customer_churn.csv in the project folder.")
    st.stop()

model = joblib.load("churn_model.pkl")
df = pd.read_csv("customer_churn.csv")
df.columns = df.columns.str.strip()

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)
df["Churn"] = df["Churn"].astype(str).str.strip()
df = df[df["Churn"].isin(["Yes", "No"])].copy()

# Sidebar navigation
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Choose a page",
    ["Dashboard", "Predict Customer", "Dataset Explorer", "Model Results"]
)

# Dashboard
if page == "Dashboard":
    st.subheader("Business Overview")

    total_customers = len(df)
    churned = (df["Churn"] == "Yes").sum()
    retained = (df["Churn"] == "No").sum()
    churn_rate = (
        churned / total_customers * 100
        if total_customers else 0
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Customers", f"{total_customers:,}")
    c2.metric("Churned Customers", f"{churned:,}")
    c3.metric("Retained Customers", f"{retained:,}")
    c4.metric("Churn Rate", f"{churn_rate:.1f}%")

    left, right = st.columns(2)

    with left:
        churn_counts = (
            df["Churn"].value_counts()
            .rename_axis("Status")
            .reset_index(name="Customers")
        )
        fig = px.pie(
            churn_counts,
            names="Status",
            values="Customers",
            title="Customer Churn Distribution",
            hole=0.45
        )
        st.plotly_chart(fig, use_container_width=True)

    with right:
        fig = px.histogram(
            df,
            x="Contract",
            color="Churn",
            barmode="group",
            title="Churn by Contract Type"
        )
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Monthly Charges Analysis")
    fig = px.histogram(
        df,
        x="MonthlyCharges",
        color="Churn",
        marginal="box",
        title="Monthly Charges vs Churn"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Customer Data Preview")
    st.dataframe(df.head(10), use_container_width=True)

# Customer prediction
elif page == "Predict Customer":
    st.subheader("🔍 Predict Customer Churn")
    st.write("Enter the customer's details below.")

    with st.form("prediction_form"):
        c1, c2, c3 = st.columns(3)

        with c1:
            gender = st.selectbox("Gender", ["Female", "Male"])
            senior = st.selectbox("Senior Citizen", [0, 1])
            partner = st.selectbox("Has Partner?", ["Yes", "No"])
            dependents = st.selectbox("Has Dependents?", ["Yes", "No"])
            tenure = st.slider("Tenure (months)", 0, 72, 12)
            phone = st.selectbox("Phone Service", ["Yes", "No"])
            multiple = st.selectbox(
                "Multiple Lines",
                ["No", "Yes", "No phone service"]
            )

        with c2:
            internet = st.selectbox(
                "Internet Service", ["DSL", "Fiber optic", "No"]
            )
            security = st.selectbox(
                "Online Security", ["Yes", "No", "No internet service"]
            )
            backup = st.selectbox(
                "Online Backup", ["Yes", "No", "No internet service"]
            )
            protection = st.selectbox(
                "Device Protection",
                ["Yes", "No", "No internet service"]
            )
            support = st.selectbox(
                "Tech Support", ["Yes", "No", "No internet service"]
            )
            tv = st.selectbox(
                "Streaming TV", ["Yes", "No", "No internet service"]
            )
            movies = st.selectbox(
                "Streaming Movies",
                ["Yes", "No", "No internet service"]
            )

        with c3:
            contract = st.selectbox(
                "Contract",
                ["Month-to-month", "One year", "Two year"]
            )
            paperless = st.selectbox(
                "Paperless Billing", ["Yes", "No"]
            )
            payment = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)"
                ]
            )
            monthly = st.number_input(
                "Monthly Charges ($)",
                min_value=0.0, max_value=500.0, value=70.0
            )
            total = st.number_input(
                "Total Charges ($)",
                min_value=0.0, max_value=100000.0, value=840.0
            )

        submitted = st.form_submit_button(
            "🚀 Predict Churn",
            use_container_width=True
        )

    if submitted:
        customer = pd.DataFrame([{
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone,
            "MultipleLines": multiple,
            "InternetService": internet,
            "OnlineSecurity": security,
            "OnlineBackup": backup,
            "DeviceProtection": protection,
            "TechSupport": support,
            "StreamingTV": tv,
            "StreamingMovies": movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly,
            "TotalCharges": total
        }])

        probability = float(model.predict_proba(customer)[0, 1])
        prediction = int(probability >= 0.5)

        st.divider()
        st.subheader("Prediction Result")

        a, b = st.columns(2)
        a.metric("Churn Probability", f"{probability:.1%}")
        b.metric(
            "Predicted Status",
            "Likely to Churn" if prediction else "Likely to Stay"
        )

        st.progress(probability)

        if prediction:
            st.warning(
                "Higher predicted churn risk. Consider reviewing "
                "customer feedback, service issues and retention offers."
            )
        else:
            st.success(
                "Lower predicted churn risk. Continue monitoring "
                "customer satisfaction."
            )

        st.caption(
            "This is a model estimate, not a guarantee of customer behavior. "
            "The 50% threshold is a configurable starting point."
        )

# Dataset explorer
elif page == "Dataset Explorer":
    st.subheader("Explore Customer Dataset")

    search = st.text_input("Search customer ID")
    view = df.copy()

    if "customerID" in view.columns and search:
        view = view[
            view["customerID"].astype(str).str.contains(
                search, case=False, na=False
            )
        ]

    st.write(f"Records found: {len(view)}")
    st.dataframe(view, use_container_width=True)

    st.download_button(
        "Download filtered CSV",
        data=view.to_csv(index=False).encode("utf-8"),
        file_name="customer_churn_filtered.csv",
        mime="text/csv"
    )

# Model results
else:
    st.subheader("Machine Learning Model Results")

    if Path("model_metrics.csv").exists():
        metrics = pd.read_csv("model_metrics.csv")
        st.dataframe(
            metrics.style.format({
                "Accuracy": "{:.2%}",
                "Precision": "{:.2%}",
                "Recall": "{:.2%}",
                "F1 Score": "{:.2%}",
                "ROC-AUC": "{:.3f}"
            }),
            use_container_width=True
        )

        fig = px.bar(
            metrics,
            x="Model",
            y=["Accuracy", "Precision", "Recall", "F1 Score"],
            barmode="group",
            title="Model Performance Comparison",
            range_y=[0, 1]
        )
        st.plotly_chart(fig, use_container_width=True)

    else:
        st.info("Run python train_model.py to generate model metrics.")