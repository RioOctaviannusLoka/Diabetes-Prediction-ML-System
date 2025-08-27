import mlflow
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV
import time
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import json
from sklearn.utils import estimator_html_repr

mlflow.set_tracking_uri("http://127.0.0.1:5000/")
mlflow.set_experiment("Diabetes Prediction")

df_train = pd.read_csv("./diabetes_prediction_preprocessing/diabetes_train.csv")
df_test = pd.read_csv("./diabetes_prediction_preprocessing/diabetes_test.csv")

X_train = df_train.drop(columns=['diabetes'])
y_train = df_train['diabetes']

X_test = df_test.drop(columns=['diabetes'])
y_test = df_test['diabetes']

pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("clf", RandomForestClassifier(random_state=42))
])

param_grid = {
    "clf__n_estimators": [100, 200],
    "clf__max_depth": [10],
    "clf__min_samples_split": [2, 5]
}

grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    cv=5,
    scoring="accuracy",
    n_jobs=-1,
    verbose=1
)

with mlflow.start_run():
    start_time = time.time()
    grid_search.fit(X_train, y_train)
    train_time = time.time() - start_time

    best_model = grid_search.best_estimator_
    best_params = grid_search.best_params_
    best_cv_score = grid_search.best_score_

    y_pred_train = best_model.predict(X_train)
    y_pred_test = best_model.predict(X_test)

    mlflow.log_metric("cv_best_score", best_cv_score)

    # Train metrics
    mlflow.log_metric("train_accuracy", accuracy_score(y_train, y_pred_train))
    mlflow.log_metric("train_precision", precision_score(y_train, y_pred_train))
    mlflow.log_metric("train_recall", recall_score(y_train, y_pred_train))
    mlflow.log_metric("train_f1", f1_score(y_train, y_pred_train))

    # Test metrics
    mlflow.log_metric("test_accuracy", accuracy_score(y_test, y_pred_test))
    mlflow.log_metric("test_precision", precision_score(y_test, y_pred_test))
    mlflow.log_metric("test_recall", recall_score(y_test, y_pred_test))
    mlflow.log_metric("test_f1", f1_score(y_test, y_pred_test))
    
    mlflow.log_metric("train_seconds", train_time)

    for param_name, param_value in best_params.items():
        mlflow.log_param(param_name, param_value)

    cm = confusion_matrix(y_train, y_pred_train)
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["No Diabetes", "Diabetes"],
                yticklabels=["No Diabetes", "Diabetes"])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.savefig("training_confusion_matrix.png")
    plt.close()
    mlflow.log_artifact("training_confusion_matrix.png")

    report = classification_report(y_test, y_pred_test, output_dict=True)
    with open("metric_info.json", "w") as f:
        json.dump(report, f, indent=4)
    mlflow.log_artifact("metric_info.json")

    with open("estimator.html", "w", encoding="utf-8") as f:
        f.write(estimator_html_repr(best_model))
    mlflow.log_artifact("estimator.html")

    mlflow.sklearn.log_model(
        sk_model=best_model,
        artifact_path="model",
        input_example=X_train.head(),
    )