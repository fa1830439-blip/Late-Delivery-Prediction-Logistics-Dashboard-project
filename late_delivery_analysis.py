import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.inspection import permutation_importance

DATA_PATH = "data/late_delivery_orders.csv"
MODEL_PATH = "models/best_late_delivery_model.pkl"
RISK_PATH = "output/order_late_delivery_risk_scores.csv"
CHART_CARRIER = "output/late_rate_by_carrier.png"
CHART_MODE = "output/late_rate_by_shipping_mode.png"
CHART_IMPORTANCE = "output/feature_importance.png"
CHART_CONFUSION = "output/confusion_matrix.png"

TARGET = "is_late"
DROP_COLS = ["order_id", "order_date", "promised_delivery_date", "actual_delivery_date", "delivery_delay_days", TARGET]

CATEGORICAL = ["carrier", "shipping_mode", "origin_city", "destination_city", "destination_province", "product_category"]
NUMERIC = ["order_value_pkr", "weight_kg", "distance_km", "order_hour", "is_weekend", "holiday_season", "promised_lead_days"]

def load_and_clean(path):
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip().str.lower()
    for col in ["carrier", "shipping_mode", "origin_city", "destination_city", "destination_province", "product_category"]:
        df[col] = df[col].astype(str).str.strip().str.title()
    df = df.drop_duplicates(subset=["order_id"])
    df["order_date"] = pd.to_datetime(df["order_date"])
    df["promised_delivery_date"] = pd.to_datetime(df["promised_delivery_date"])
    df["actual_delivery_date"] = pd.to_datetime(df["actual_delivery_date"])
    df["promised_lead_days"] = (df["promised_delivery_date"] - df["order_date"]).dt.days
    df["is_weekend"] = df["is_weekend"].astype(int)
    df["holiday_season"] = df["holiday_season"].astype(int)
    df[TARGET] = df[TARGET].astype(int)
    return df

def build_models():
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=8, class_weight="balanced", random_state=42)
    }
    try:
        from xgboost import XGBClassifier
        models["XGBoost"] = XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.08, subsample=0.9, colsample_bytree=0.9, eval_metric="logloss", random_state=42)
    except Exception:
        models["Gradient Boosting"] = GradientBoostingClassifier(n_estimators=200, max_depth=3, learning_rate=0.08, random_state=42)
    return models

def main():
    df = load_and_clean(DATA_PATH)
    X = df.drop(columns=DROP_COLS)
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

    preprocessor = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("num", StandardScaler(), NUMERIC)
    ])

    results = {}
    best_model, best_name, best_auc = None, None, -1
    for name, clf in build_models().items():
        pipe = Pipeline([("preprocessor", preprocessor), ("classifier", clf)])
        pipe.fit(X_train, y_train)
        prob = pipe.predict_proba(X_test)[:, 1]
        pred = pipe.predict(X_test)
        auc = roc_auc_score(y_test, prob)
        results[name] = auc
        print(f"\n=== {name} ===")
        print(classification_report(y_test, pred))
        print("ROC-AUC:", round(auc, 3))
        if auc > best_auc:
            best_model, best_name, best_auc = pipe, name, auc

    print("\nBest model:", best_name, "ROC-AUC:", round(best_auc, 3))
    joblib.dump(best_model, MODEL_PATH)

    df["predicted_late_probability"] = best_model.predict_proba(X)[:, 1]
    df["risk_tier"] = pd.cut(df["predicted_late_probability"], bins=[-0.01, 0.25, 0.50, 0.75, 1.01], labels=["Low", "Medium", "High", "Critical"])
    df[["order_id", "carrier", "shipping_mode", "destination_city", "order_value_pkr", "predicted_late_probability", "risk_tier", TARGET]].to_csv(RISK_PATH, index=False)

    carrier_rate = df.groupby("carrier")[TARGET].mean().sort_values(ascending=False)
    carrier_rate.plot(kind="bar", color="#d9534f")
    plt.title("Late Delivery Rate by Carrier")
    plt.ylabel("Late Delivery Rate")
    plt.tight_layout()
    plt.savefig(CHART_CARRIER)
    plt.close()

    mode_rate = df.groupby("shipping_mode")[TARGET].mean().sort_values(ascending=False)
    mode_rate.plot(kind="bar", color="#5bc0de")
    plt.title("Late Delivery Rate by Shipping Mode")
    plt.ylabel("Late Delivery Rate")
    plt.tight_layout()
    plt.savefig(CHART_MODE)
    plt.close()

    try:
        result = permutation_importance(best_model, X_test, y_test, n_repeats=5, random_state=42, scoring="roc_auc")
        imp = pd.Series(result.importances_mean, index=X.columns).sort_values(ascending=False).head(15)
        imp.plot(kind="barh", color="#5cb85c")
        plt.title("Top Features Driving Late Delivery Risk")
        plt.xlabel("Mean ROC-AUC Decrease")
        plt.tight_layout()
        plt.savefig(CHART_IMPORTANCE)
        plt.close()
    except Exception as e:
        print("Feature importance skipped:", e)

    pred_test = best_model.predict(X_test)
    cm = confusion_matrix(y_test, pred_test)
    disp = ConfusionMatrixDisplay(cm)
    disp.plot()
    plt.title(f"Confusion Matrix - {best_name}")
    plt.tight_layout()
    plt.savefig(CHART_CONFUSION)
    plt.close()

    print("Saved model:", MODEL_PATH)
    print("Saved risk scores:", RISK_PATH)
    print("Saved charts in output/ folder")

if __name__ == "__main__":
    main()
