
import os

import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier

DATA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "placement_dataset.csv")

FEATURES = ["branch_encoded", "cgpa", "atkt", "internship", "project",
            "aptitude", "programming", "communication"]


# ---------------------------------------------------------------- DATABASE
def connect_db():
    """Return (connection, cursor) or (None, None) if MySQL is not available."""
    try:
        import mysql.connector

        conn = mysql.connector.connect(
            host=os.getenv("DB_HOST", "localhost"),
            user=os.getenv("DB_USER", "root"),
            password=os.getenv("DB_PASSWORD", ""),
            database=os.getenv("DB_NAME", "placement_db"),
        )
        print("MySQL connected successfully")
        return conn, conn.cursor()
    except Exception as err:
        print(f"MySQL not connected ({err}). Predictions will not be saved.")
        return None, None


# ---------------------------------------------------------------- MAIN
def main():
    conn, cursor = connect_db()

    # LOAD DATA
    df = pd.read_csv(DATA_FILE)
    print("CSV loaded successfully:", df.shape)

    # Students with an ATKT (backlog) have no CGPA in the dataset, so missing CGPA -> 0
    df["cgpa"] = df["cgpa"].fillna(0)
    df["atkt"] = (df["backlog"] != "0").astype(int)  # 1 = has ATKT, 0 = no backlog

    # Label encoding
    branch_encoder = LabelEncoder()
    df["branch_encoded"] = branch_encoder.fit_transform(df["branch"])

    # Encode target
    df["placed_code"] = df["placed"].map({"Placed": 1, "Not Placed": 0})

    # Features and target ('salary' is not used: it is only known after placement)
    X = df[FEATURES]
    y = df["placed_code"]

    # Hold out 25% of the data to test the model on students it has not seen.
    # stratify keeps the same Placed / Not Placed ratio in both sets.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y)

    # TRAIN MODEL
    model = DecisionTreeClassifier(random_state=42)
    model.fit(X_train, y_train)
    print("Model trained successfully")

    # EVALUATE
    pred = model.predict(X_test)
    print("\nModel evaluation on test data")
    print("Accuracy :", round(accuracy_score(y_test, pred), 3))
    print("Precision:", round(precision_score(y_test, pred), 3))
    print("Recall   :", round(recall_score(y_test, pred), 3))
    print("F1 score :", round(f1_score(y_test, pred), 3))
    print("Confusion matrix [[TN, FP], [FN, TP]]:")
    print(confusion_matrix(y_test, pred))

    # USER INPUT
    print("\nSTUDENT PLACEMENT PREDICTION")
    print("Enter student details:")
    name = input("Name: ")

    branches = list(branch_encoder.classes_)
    branch = input(f"Branch {branches}: ").strip().upper()
    if branch not in branches:
        raise SystemExit(f"Branch must be one of {branches}")
    branch_encoded = branch_encoder.transform([branch])[0]

    atkt = int(input("Backlog / ATKT? (0 = No backlog, 1 = ATKT): "))
    cgpa = 0.0 if atkt == 1 else float(input("CGPA: "))
    internship = int(input("Number of internships: "))
    project = int(input("Number of projects: "))
    aptitude = int(input("Aptitude score (0-100): "))
    programming = int(input("Programming score (0-100): "))
    communication = int(input("Communication score (0-100): "))

    # PREDICTION
    student = pd.DataFrame(
        [[branch_encoded, cgpa, atkt, internship, project,
          aptitude, programming, communication]],
        columns=FEATURES)

    placed_string = "Placed" if int(model.predict(student)[0]) == 1 else "Not Placed"
    print("\nPlacement Prediction:", placed_string)

    # INSERT INTO DATABASE
    if conn is not None:
        cursor.execute(
            """INSERT INTO user_prediction
               (name, branch, cgpa, backlog, internship, project,
                aptitude, programming, communication, placed)
               VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
            (name, branch, cgpa, "ATKT" if atkt else "0", internship, project,
             aptitude, programming, communication, placed_string))
        conn.commit()
        print("User data saved to database successfully")
        cursor.close()
        conn.close()


if __name__ == "__main__":
    main()
