"""Streamlit front end for the Loan Approval Prediction System.

Run with:  streamlit run app.py
"""
import json

import pandas as pd
import streamlit as st

import config
from src import visualizations as viz
from src.data_preprocessing import data_quality_report, load_dataset
from src.prediction import explain_prediction, load_model, predict_applicant

st.set_page_config(page_title="Loan Approval Prediction", page_icon="🏦", layout="wide")

PAGES = ["📊  Overview Dashboard", "🧮  Loan Prediction", "📈  Model Analytics", "ℹ️  About the Model"]

# Synthetic sample applicants for quick testing (made up, not real people).
# Their outcomes are produced by the trained model, not hardcoded.
SAMPLE_APPLICANTS = {
    "Enter my own values": None,
    "Synthetic sample A - high credit, long employment": dict(income=120000, credit_score=780, loan_amount=15000, years_employed=15),
    "Synthetic sample B - low credit, large loan": dict(income=40000, credit_score=420, loan_amount=40000, years_employed=2),
    "Synthetic sample C - borderline profile": dict(income=80000, credit_score=600, loan_amount=25000, years_employed=12),
}


# ---------------------------------------------------------------- loading helpers
def load_css() -> None:
    try:
        st.markdown(f"<style>{config.CSS_PATH.read_text()}</style>", unsafe_allow_html=True)
    except FileNotFoundError:
        st.warning("assets/styles.css not found - running with default styling.")


@st.cache_data
def get_dataset() -> pd.DataFrame:
    return load_dataset()


@st.cache_data
def get_reports():
    """Metrics JSON and the model comparison table written by train_model.py."""
    with open(config.METRICS_JSON) as f:
        metrics = json.load(f)
    return metrics, pd.read_csv(config.COMPARISON_CSV)


@st.cache_resource
def get_model():
    return load_model()


def show_chart(fig) -> None:
    """Display a Plotly figure full-width (works across Streamlit versions)."""
    try:
        st.plotly_chart(fig, width="stretch")
    except TypeError:
        st.plotly_chart(fig, use_container_width=True)


# ---------------------------------------------------------------- UI helpers
def page_header(title: str, subtitle: str) -> None:
    st.markdown(f'<div class="page-title">{title}</div><div class="page-subtitle">{subtitle}</div>',
                unsafe_allow_html=True)


def kpi_card(label: str, value: str, sub: str = "", accent: bool = False) -> str:
    css = "card kpi-accent" if accent else "card"
    return (f'<div class="{css}"><div class="kpi-label">{label}</div>'
            f'<div class="kpi-value">{value}</div><div class="kpi-sub">{sub}</div></div>')


def kpi_row(cards: list) -> None:
    for column, html in zip(st.columns(len(cards)), cards):
        column.markdown(html, unsafe_allow_html=True)


# ---------------------------------------------------------------- pages
def page_overview(df: pd.DataFrame) -> None:
    page_header("Overview Dashboard", "Live statistics calculated from data/loan_approval.csv")

    total = len(df)
    approved = int(df[config.TARGET].sum())
    rejected = total - approved
    kpi_row([
        kpi_card("Total applications", f"{total:,}", "Rows in the dataset", accent=True),
        kpi_card("Approved", f"{approved:,}", "loan_approved = True"),
        kpi_card("Rejected", f"{rejected:,}", "loan_approved = False"),
        kpi_card("Approval rate", f"{approved / total:.1%}", "Approved / total"),
    ])
    kpi_row([
        kpi_card("Average income", f"{df['income'].mean():,.0f}", "Annual, as given in dataset"),
        kpi_card("Average credit score", f"{df['credit_score'].mean():.0f}", f"Range {df['credit_score'].min()}-{df['credit_score'].max()}"),
        kpi_card("Average loan amount", f"{df['loan_amount'].mean():,.0f}", "Requested amount"),
        kpi_card("Average years employed", f"{df['years_employed'].mean():.1f}", f"Max {df['years_employed'].max()} years"),
    ])

    left, right = st.columns(2)
    with left:
        show_chart(viz.approval_donut(df))
    with right:
        show_chart(viz.approval_rate_by_credit_band(df))

    left, right = st.columns(2)
    with left:
        show_chart(viz.feature_histogram(df, "income", "Income distribution by outcome"))
    with right:
        show_chart(viz.feature_histogram(df, "credit_score", "Credit score distribution by outcome"))

    left, right = st.columns(2)
    with left:
        show_chart(viz.feature_histogram(df, "loan_amount", "Loan amount distribution by outcome"))
    with right:
        show_chart(viz.feature_histogram(df, "years_employed", "Employment duration by outcome"))

    left, right = st.columns([3, 2])
    with left:
        show_chart(viz.correlation_heatmap(df))
    with right:
        show_chart(viz.feature_box_by_status(df, "credit_score"))

    st.subheader("Dataset summary")
    summary = df[config.FEATURES].describe().T.round(1)
    summary.index = [config.FEATURE_LABELS[i] for i in summary.index]
    st.dataframe(summary)

    quality = data_quality_report(df)
    st.caption(f"Data quality: {quality['missing_values']} missing values, {quality['duplicate_rows']} duplicate rows, "
               f"{quality['negative_values']} negative values, {quality['credit_score_out_of_range']} credit scores outside 300-850.")


def apply_sample() -> None:
    """Callback: copy the chosen sample applicant into the form fields."""
    sample = SAMPLE_APPLICANTS[st.session_state["sample_choice"]]
    if sample:
        for feature, value in sample.items():
            st.session_state[f"in_{feature}"] = value


def page_prediction(df: pd.DataFrame, metrics: dict) -> None:
    page_header("Loan Prediction", "Enter applicant details to estimate the chance of approval")

    best_name = metrics["best_model"]
    defaults = dict(income=75000, credit_score=650, loan_amount=20000, years_employed=5)
    for feature, value in defaults.items():
        st.session_state.setdefault(f"in_{feature}", value)

    st.selectbox("Quick start (optional)", list(SAMPLE_APPLICANTS), key="sample_choice", on_change=apply_sample,
                 help="Synthetic sample applicants for testing. They are not real people.")

    form_col, result_col = st.columns([1, 1])
    with form_col:
        with st.form("loan_form"):
            st.markdown("**Financial details**")
            c1, c2 = st.columns(2)
            income = c1.number_input("Annual income", min_value=0, max_value=1_000_000, step=1000, key="in_income",
                                     help="Same units as the training data (currency not specified in the dataset).")
            loan_amount = c2.number_input("Loan amount requested", min_value=500, max_value=500_000, step=500, key="in_loan_amount")
            st.markdown("**Credit and employment**")
            c3, c4 = st.columns(2)
            credit_score = c3.number_input("Credit score (300-850)", min_value=300, max_value=850, step=1, key="in_credit_score")
            years_employed = c4.number_input("Years employed", min_value=0, max_value=50, step=1, key="in_years_employed")
            submitted = st.form_submit_button("Predict loan outcome")

    with result_col:
        if not submitted:
            st.markdown('<div class="card"><div class="kpi-label">Result</div>'
                        '<div class="result-sub">Fill in the form and press <b>Predict loan outcome</b>. '
                        'The prediction comes from the trained model, not from fixed rules.</div></div>',
                        unsafe_allow_html=True)
        else:
            applicant = dict(income=income, credit_score=credit_score, loan_amount=loan_amount, years_employed=years_employed)
            try:
                result = predict_applicant(get_model(), applicant)
            except ValueError as error:
                st.error(f"Please correct the input: {error}")
            else:
                show_result(applicant, result, df, metrics, best_name)

    st.markdown('<div class="disclaimer">Educational prediction system built for learning. It is <b>not</b> a bank '
                'lending decision, and it was trained on a synthetic dataset.</div>', unsafe_allow_html=True)


def show_result(applicant: dict, result: dict, df: pd.DataFrame, metrics: dict, best_name: str) -> None:
    approved, probability = result["approved"], result["probability"]
    css, title = ("result-approved", "Likely APPROVED") if approved else ("result-rejected", "Likely REJECTED")
    st.markdown(f'<div class="{css}"><div class="result-title">{title}</div>'
                f'<div class="result-sub">Estimated approval probability: <b>{probability:.1%}</b> '
                f'(model: {best_name})</div></div>', unsafe_allow_html=True)
    show_chart(viz.probability_gauge(probability))

    # Warn when the input lies outside the data the model was trained on.
    outside = [config.FEATURE_LABELS[f] for f in config.FEATURES
               if not df[f].min() <= applicant[f] <= df[f].max()]
    if outside:
        st.warning("Outside the range seen in training data for: " + ", ".join(outside) +
                   ". Treat this prediction with extra caution.")

    st.markdown("**Why this prediction?**")
    importance = metrics["models"][best_name]["feature_importance"]
    for _, favourable, sentence in explain_prediction(applicant, df, importance):
        pill = '<span class="pill pill-good">Favourable</span>' if favourable else '<span class="pill pill-bad">Weaker</span>'
        st.markdown(f"{pill} {sentence}", unsafe_allow_html=True)
    top = max(importance, key=importance.get)
    st.caption(f"Features are listed by how much the model relies on them. "
               f"The most influential feature is {config.FEATURE_LABELS[top].lower()}.")


def page_analytics(metrics: dict, results: pd.DataFrame) -> None:
    page_header("Model Analytics", "All figures come from train_model.py (held-out test set and cross-validation)")

    best_name = metrics["best_model"]
    best = results[results["model"] == best_name].iloc[0]
    kpi_row([
        kpi_card("Selected model", best_name, "Best cross-validated ROC-AUC", accent=True),
        kpi_card("Test accuracy", f"{best['accuracy']:.1%}", f"{metrics['test_rows']} unseen applications"),
        kpi_card("Precision / Recall", f"{best['precision']:.3f} / {best['recall']:.3f}", "Test set"),
        kpi_card("F1-score / ROC-AUC", f"{best['f1']:.3f} / {best['roc_auc']:.3f}", "Test set"),
    ])
    st.info("Accuracy is very high because this synthetic dataset's labels follow a hidden scoring rule built from "
            "these same four features. See *About the Model* for the full explanation. Real lending data would score lower.")

    tab_table, tab_bars, tab_roc, tab_cm, tab_imp = st.tabs(
        ["Comparison table", "Metric charts", "ROC curves", "Confusion matrix", "Feature importance"])

    with tab_table:
        table = results.rename(columns={
            "model": "Model", "cv_accuracy_mean": "CV accuracy", "cv_accuracy_std": "CV acc. std",
            "cv_f1_mean": "CV F1", "cv_roc_auc_mean": "CV ROC-AUC", "cv_roc_auc_std": "CV AUC std",
            "accuracy": "Test accuracy", "precision": "Test precision", "recall": "Test recall",
            "f1": "Test F1", "roc_auc": "Test ROC-AUC"})
        st.dataframe(table, hide_index=True)
        st.caption(f"CV = {metrics['cv_folds']}-fold stratified cross-validation on the training set. "
                   "Test = 20% hold-out set never used for tuning or model selection.")
    with tab_bars:
        show_chart(viz.metric_comparison(results))
        left, right = st.columns(2)
        with left:
            show_chart(viz.single_metric_bar(results, "accuracy", "Test accuracy"))
        with right:
            show_chart(viz.single_metric_bar(results, "roc_auc", "Test ROC-AUC"))
    with tab_roc:
        show_chart(viz.roc_curves(metrics["models"]))
    with tab_cm:
        choice = st.selectbox("Model", list(metrics["models"]), index=list(metrics["models"]).index(best_name), key="cm_model")
        details = metrics["models"][choice]
        left, right = st.columns([1, 1])
        with left:
            show_chart(viz.confusion_matrix_fig(details["confusion_matrix"], choice))
        with right:
            report = pd.DataFrame(details["classification_report"]).T.round(3)
            st.markdown("**Classification report**")
            st.dataframe(report)
            st.caption(f"Best hyperparameters: {details['best_params']}")
    with tab_imp:
        choice = st.selectbox("Model", list(metrics["models"]), index=list(metrics["models"]).index(best_name), key="imp_model")
        show_chart(viz.importance_bar(metrics["models"][choice]["feature_importance"], choice))
        st.caption("Permutation importance is model-agnostic, so it works for all six algorithms, including KNN and SVM.")


def page_about(metrics: dict, results: pd.DataFrame, df: pd.DataFrame) -> None:
    page_header("About the Model", "How this project works, explained step by step")
    best_name = metrics["best_model"]
    best = results[results["model"] == best_name].iloc[0]
    q = metrics["data_quality"]

    st.markdown(f"""
### Project overview
This project predicts whether a loan application is likely to be approved using four applicant details:
income, credit score, loan amount and years employed. It follows a full machine learning workflow:
data inspection, preprocessing, EDA, training six algorithms, cross-validation, tuning, evaluation and deployment in this app.

### Dataset
`loan_approval.csv` has **{q['rows']:,} rows** and {q['columns']} columns (name, city, income, credit_score, loan_amount,
years_employed, points, loan_approved). It looks synthetic (generated names and cities), so it contains no real people.
There are {q['missing_values']} missing values and {q['duplicate_rows']} duplicate rows. The source and licence were not provided with the file.

### Feature selection
| Column | Used? | Reason |
|---|---|---|
| income, credit_score, loan_amount, years_employed | Yes | Genuine applicant attributes available in the form |
| name | No | {config.EXCLUDED_COLUMNS['name']} |
| city | No | {config.EXCLUDED_COLUMNS['city']} |
| points | No | {config.EXCLUDED_COLUMNS['points']} |

### Preprocessing
Missing values would be filled with the median and features are standardised (mean 0, spread 1) inside a scikit-learn
`Pipeline`. Because this happens inside the pipeline, the scaler learns only from training folds, which prevents leakage.

### Algorithms
Logistic Regression, Decision Tree, Random Forest, K-Nearest Neighbors, SVM and Gradient Boosting. Each one is tuned with
`GridSearchCV` (small grids, {metrics['cv_folds']}-fold stratified cross-validation, ROC-AUC scoring).

### Training and testing
The data is split 80/20 with stratification ({metrics['train_rows']:,} training and {metrics['test_rows']:,} test rows). All tuning and
model selection use only the training set. The test set is used once at the end for the reported metrics.

### Final model: {best_name}
It had the highest cross-validated ROC-AUC (ties would go to the lower variance). On the unseen test set it scored
accuracy **{best['accuracy']:.1%}**, precision **{best['precision']:.3f}**, recall **{best['recall']:.3f}**,
F1 **{best['f1']:.3f}** and ROC-AUC **{best['roc_auc']:.3f}**.

### Why is accuracy so high?
This is above the 80-85% range you might expect, so it was investigated rather than celebrated. Removing `points` removed the direct leak,
yet accuracy stayed high. The reason: in this dataset `points` is almost entirely computed from the four features
(a Gradient Boosting regressor reproduces it with R² of about 0.99), and approval is exactly `points >= 60`. So the label is a hidden rule over
income, credit score, loan amount and years employed. The model is learning that rule, which is legitimate, but it means the score reflects
how neatly synthetic data was generated, not how well the model would handle real bank decisions. Almost every error sits at the 55-60 points boundary.

### Limitations
- Synthetic data with a rule-based label; real-world performance would be lower and messier.
- Only four features. Real lenders also look at debts, repayment history, collateral and more.
- Income currency and loan term are not specified in the dataset.
- No fairness audit across demographic groups was possible because such attributes are absent.
- Not a bank decision tool.

### Future improvements
- Test on a real, licensed lending dataset and compare results.
- Add probability calibration plots and a decision-threshold slider.
- Add SHAP explanations for each prediction.
- Add automated unit tests and a retraining script that logs experiments.
""", unsafe_allow_html=False)


# ---------------------------------------------------------------- main
def main() -> None:
    load_css()
    try:
        df = get_dataset()
        metrics, results = get_reports()
        get_model()
    except FileNotFoundError as error:
        st.error(f"{error}\n\nRun `python train_model.py` in the terminal first, then refresh this page.")
        st.stop()

    with st.sidebar:
        st.markdown('<div class="brand">🏦 LoanSense</div><div class="brand-sub">Loan Approval Prediction System</div>',
                    unsafe_allow_html=True)
        page = st.radio("Navigation", PAGES, label_visibility="collapsed")
        st.markdown("---")
        st.caption(f"Model: {metrics['best_model']}\n\nTrained on {metrics['train_rows']:,} applications")

    if page == PAGES[0]:
        page_overview(df)
    elif page == PAGES[1]:
        page_prediction(df, metrics)
    elif page == PAGES[2]:
        page_analytics(metrics, results)
    else:
        page_about(metrics, results, df)


if __name__ == "__main__":
    main()
