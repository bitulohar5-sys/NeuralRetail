import pandas as pd
import numpy as np
import os
import pickle

from prophet import Prophet
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error

import mlflow
from mlflow.tracking import MlflowClient


# -----------------------------
# MLflow Setup
# -----------------------------
mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("demand-forecasting")

print("Tracking URI:", mlflow.get_tracking_uri())


# -----------------------------
# Load Data
# -----------------------------
processed_path = "data/processed/data.csv"
raw_path = "data/data.csv"

if os.path.exists(processed_path) and os.stat(processed_path).st_size > 0:
    print("Using processed data...")
    df = pd.read_csv(processed_path)
else:
    print("Using raw data...")
    df = pd.read_csv(raw_path)

print(df.head())


# -----------------------------
# Train Model
# -----------------------------
with mlflow.start_run(run_name="prophet_baseline"):

    # Parameters
    mlflow.log_param("model_type", "Prophet")
    mlflow.log_param("periods", 30)

    # Train model
    model = Prophet()
    model.fit(df)

    # Forecast
    future = model.make_future_dataframe(periods=30)
    forecast = model.predict(future)

    print("Model trained & forecast generated")

    # -----------------------------
    # Metrics
    # -----------------------------
    y_true = df["y"].values
    y_pred = forecast["yhat"][:len(df)].values

    mape = mean_absolute_percentage_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))

    mlflow.log_metric("MAPE", mape)
    mlflow.log_metric("RMSE", rmse)

    print("MAPE:", mape)
    print("RMSE:", rmse)

    # -----------------------------
    # Log Dataset
    # -----------------------------
    dataset_path = processed_path if os.path.exists(processed_path) else raw_path
    mlflow.log_artifact(dataset_path)

    # -----------------------------
    # Save Model (manual)
    # -----------------------------
    model_path = "prophet_model.pkl"

    with open(model_path, "wb") as f:
        pickle.dump(model, f)

    # Log model file
    mlflow.log_artifact(model_path)

    # -----------------------------
    # Register Model
    # -----------------------------
    client = MlflowClient()
    model_name = "DemandForecastModel"

    run_id = mlflow.active_run().info.run_id

    # ✅ Correct artifact path
    artifact_uri = f"runs:/{run_id}/prophet_model.pkl"

    try:
        client.create_registered_model(model_name)
    except:
        pass

    result = client.create_model_version(
        name=model_name,
        source=artifact_uri,
        run_id=run_id
    )

    client.transition_model_version_stage(
        name=model_name,
        version=result.version,
        stage="Staging"
    )

    print("Model registered & moved to STAGING")


print("Done!")