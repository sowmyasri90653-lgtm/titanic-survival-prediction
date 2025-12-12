import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import joblib

def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    # Drop irrelevant columns
    df = df.copy()
    df = df.drop(columns=["PassengerId", "Name"], errors="ignore")

    # Fill missing Age with median
    if "Age" in df.columns:
        df["Age"] = df["Age"].replace("", np.nan)
        df["Age"] = pd.to_numeric(df["Age"], errors="coerce")
        df["Age"].fillna(df["Age"].median(), inplace=True)

    # Fill missing Embarked with mode
    if "Embarked" in df.columns:
        df["Embarked"].fillna(df["Embarked"].mode()[0], inplace=True)

    # Encode categorical features
    df["Sex"] = df["Sex"].map({"male": 0, "female": 1})
    df["Embarked"] = df["Embarked"].map({"S": 0, "C": 1, "Q": 2})

    return df

def main():
    print("=== Titanic Survival Predictor ===")

    df = pd.read_csv("data/titanic.csv")
    df = preprocess(df)

    X = df.drop("Survived", axis=1)
    y = df["Survived"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train_scaled, y_train)

    y_pred = clf.predict(X_test_scaled)

    print("\nAccuracy:", accuracy_score(y_test, y_pred))
    print("\nClassification Report:\n", classification_report(y_test, y_pred))

    joblib.dump(clf, "titanic_model.pkl")
    joblib.dump(scaler, "scaler.pkl")
    print("\nSaved model to 'titanic_model.pkl' and scaler to 'scaler.pkl'")

if __name__ == "__main__":
    main()
