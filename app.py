import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold
from sklearn.model_selection import train_test_split
from sklearn.inspection import permutation_importance
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    AdaBoostClassifier,
    ExtraTreesClassifier,
)
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
)

st.set_page_config(page_title="AGTR1 ML Classifier Benchmark", layout="wide")
RANDOM_STATE = 42

st.title("AGTR1 QSAR: Ensemble Classifier Comparison")
st.caption(
    "Interactive comparison of HistGradientBoosting, AdaBoost, and ExtraTrees "
    "on 821 ChEMBL AGTR1 compounds using stratified 80/20 split."
)


@st.cache_data
def load_and_preprocess():
    desc = pd.read_excel("AGTR_Cleaned_desc.xlsx").drop_duplicates(subset="NAME")
    activity = pd.read_excel("AGTR_Activity.xlsx").drop_duplicates(subset="Molecule ChEMBL ID")

    df = pd.merge(
        activity[["Molecule ChEMBL ID", "pIC50"]],
        desc,
        left_on="Molecule ChEMBL ID",
        right_on="NAME",
        how="inner",
    )
    df["pIC50"] = pd.to_numeric(df["pIC50"], errors="coerce")
    df = df.dropna(subset=["pIC50"]).reset_index(drop=True)
    df["Class"] = (df["pIC50"] >= 6).astype(int)

    X = df.drop(columns=["NAME", "Molecule ChEMBL ID", "pIC50", "Class"], errors="ignore")
    X = X.select_dtypes(include=np.number).apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.loc[:, X.notna().any(axis=0)]
    X = X.loc[:, X.abs().max(axis=0, skipna=True) < 1e10]

    # Mean imputation + variance filter
    imputer = SimpleImputer(strategy="mean")
    X = pd.DataFrame(imputer.fit_transform(X), columns=X.columns, index=df.index)

    vt = VarianceThreshold()
    X = pd.DataFrame(vt.fit_transform(X), columns=X.columns[vt.get_support()], index=df.index)

    # Activity correlation filter (|r| >= 0.10)
    act_corr = X.corrwith(df["pIC50"]).abs()
    selected = act_corr[act_corr >= 0.10].sort_values(ascending=False).index.tolist()
    X = X[selected].copy()

    # Collinearity filter (r > 0.65)
    corr_matrix = X.corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    drop_cols = [col for col in upper.columns if any(upper[col] > 0.65)]
    X = X.drop(columns=drop_cols)

    return df, X, df["Class"].copy()


def get_models():
    return {
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.08, max_leaf_nodes=15,
            l2_regularization=1.0, random_state=RANDOM_STATE
        ),
        "AdaBoost": AdaBoostClassifier(
            n_estimators=200, learning_rate=0.5, random_state=RANDOM_STATE
        ),
        "ExtraTrees": ExtraTreesClassifier(
            n_estimators=300, max_features="sqrt", class_weight="balanced",
            random_state=RANDOM_STATE, n_jobs=-1
        ),
    }


@st.cache_data
def train_and_evaluate(test_size: float, top_n: int):
    df, X, y = load_and_preprocess()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=y
    )

    rows = []
    details = {}

    for name, clf in get_models().items():
        # Feature selection on training set
        clf.fit(X_train, y_train)
        if name == "HistGradientBoosting":
            perm = permutation_importance(
                clf, X_train, y_train, n_repeats=5, random_state=RANDOM_STATE, scoring="accuracy"
            )
            imp = pd.Series(perm.importances_mean, index=X_train.columns)
        else:
            imp = pd.Series(clf.feature_importances_, index=X_train.columns)

        top_features = imp.sort_values(ascending=False).head(top_n).index.tolist()

        # Final model on top descriptors
        final_clf = get_models()[name]
        final_clf.fit(X_train[top_features], y_train)
        y_pred = final_clf.predict(X_test[top_features])
        y_prob = final_clf.predict_proba(X_test[top_features])[:, 1]

        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        prec_curve, rec_curve, _ = precision_recall_curve(y_test, y_prob)

        rows.append({
            "Model": name,
            "Accuracy (%)": round(accuracy_score(y_test, y_pred) * 100, 2),
            "ROC-AUC": round(roc_auc_score(y_test, y_prob), 4),
            "Precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
            "Recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
            "F1-Score": round(f1_score(y_test, y_pred, zero_division=0), 4),
            "MCC": round(matthews_corrcoef(y_test, y_pred), 4),
            "Top Descriptors": ", ".join(top_features),
        })

        details[name] = {
            "cm": cm,
            "fpr": fpr,
            "tpr": tpr,
            "auc": roc_auc_score(y_test, y_prob),
            "prec_curve": prec_curve,
            "rec_curve": rec_curve,
            "top_features": top_features,
            "importances": imp.sort_values(ascending=False).head(top_n),
        }

    return pd.DataFrame(rows), details, df, X.shape[1]


# --- Sidebar Controls ---
st.sidebar.header("Model Settings")
test_size = st.sidebar.slider("Test Set Size", 0.15, 0.30, 0.20, 0.05)
top_n = st.sidebar.slider("Top Descriptors to Select", 3, 10, 5, 1)

results_df, details, raw_df, n_filtered = train_and_evaluate(test_size, top_n)

tab1, tab2, tab3 = st.tabs([
    "Model Comparison",
    "ROC, PR & Confusion Matrices",
    "Feature Importance & Data",
])

with tab1:
    st.subheader("Test Set Performance Summary")
    st.dataframe(results_df, use_container_width=True)

    fig_bar, ax_bar = plt.subplots(figsize=(7, 3.8))
    plot_df = results_df.set_index("Model")[["Accuracy (%)"]]
    plot_df.plot(kind="bar", ax=ax_bar, legend=False, color=["#2b6cb0", "#38a169", "#d69e2e"], edgecolor="black")
    ax_bar.set_ylabel("Accuracy (%)")
    ax_bar.set_ylim(0, 105)
    ax_bar.set_title("Model Accuracy Comparison")
    plt.xticks(rotation=0)
    st.pyplot(fig_bar)

with tab2:
    col1, col2 = st.columns(2)
    with col1:
        fig_roc, ax_roc = plt.subplots(figsize=(5, 4))
        for name, d in details.items():
            ax_roc.plot(d["fpr"], d["tpr"], lw=2, label=f"{name} (AUC={d['auc']:.3f})")
        ax_roc.plot([0, 1], [0, 1], "k--")
        ax_roc.set_xlabel("False Positive Rate")
        ax_roc.set_ylabel("True Positive Rate")
        ax_roc.set_title("ROC Curves")
        ax_roc.legend(loc="lower right")
        ax_roc.grid(True)
        st.pyplot(fig_roc)

    with col2:
        fig_pr, ax_pr = plt.subplots(figsize=(5, 4))
        for name, d in details.items():
            ax_pr.plot(d["rec_curve"], d["prec_curve"], lw=2, label=name)
        ax_pr.set_xlabel("Recall")
        ax_pr.set_ylabel("Precision")
        ax_pr.set_title("Precision-Recall Curves")
        ax_pr.legend(loc="lower left")
        ax_pr.grid(True)
        st.pyplot(fig_pr)

    st.subheader("Confusion Matrices")
    cm_cols = st.columns(3)
    for col, (name, d) in zip(cm_cols, details.items()):
        with col:
            fig_cm, ax_cm = plt.subplots(figsize=(3.5, 3))
            sns.heatmap(
                d["cm"], annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=["Inactive", "Active"], yticklabels=["Inactive", "Active"], ax=ax_cm
            )
            ax_cm.set_xlabel("Predicted")
            ax_cm.set_ylabel("Actual")
            ax_cm.set_title(name)
            st.pyplot(fig_cm)

with tab3:
    c1, c2, c3 = st.columns(3)
    c1.metric("Total Compounds", len(raw_df))
    c2.metric("Active (pIC50 ≥ 6)", int(raw_df["Class"].sum()))
    c3.metric("Descriptors After Filtering", n_filtered)

    st.subheader(f"Top {top_n} Selected Descriptors per Model")
    imp_cols = st.columns(3)
    for col, (name, d) in zip(imp_cols, details.items()):
        with col:
            st.markdown(f"**{name}**")
            st.dataframe(
                d["importances"].rename("Importance").reset_index().rename(columns={"index": "Descriptor"}),
                use_container_width=True,
                hide_index=True,
            )