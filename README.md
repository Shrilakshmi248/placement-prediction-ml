# Student Placement Prediction using a Decision Tree

A Python project that predicts whether a student will be placed, based on branch, CGPA,
backlog (ATKT) status, internships, projects, and aptitude, programming and communication
scores. It uses a Decision Tree classifier and can store each prediction in a MySQL database.

## Features
- Handles missing CGPA (students with an ATKT have no CGPA, so it is set to 0)
- Encodes the branch column with LabelEncoder and converts backlog status to an ATKT flag
- Stratified 75/25 train-test split so the model is tested on students it has not seen
- Evaluates with accuracy, precision, recall, F1 score and a confusion matrix
- Command-line input for a new student's details
- Optional MySQL storage of each prediction (skipped automatically if MySQL is not set up)

## Tech Stack
Python, Pandas, NumPy, scikit-learn, MySQL (mysql-connector-python)

## Dataset
`placement_dataset.csv`: 1,000 students, 11 columns (name, branch, cgpa, backlog, internship,
project, aptitude, programming, communication, placed, salary).
- Branches: CS, ENTC, MECH, A&R
- 926 Not Placed and 74 Placed (imbalanced)
- The `salary` column is not used for training, because salary is only known after a student
  is placed and would leak the answer.

## Results (25% test set, 250 students)
| Metric | Score |
|---|---|
| Accuracy | 0.992 |
| Precision (Placed) | 1.000 |
| Recall (Placed) | 0.889 |
| F1 score (Placed) | 0.941 |

Confusion matrix: 232 Not Placed students correctly predicted, 16 of 18 Placed students
correctly predicted, 2 Placed students missed, 0 false alarms.

Note: because only 7.4% of students are placed, a model that always predicts "Not Placed"
would already score 92.8% accuracy. Precision, recall and F1 on the "Placed" class give a
more honest picture. The very high scores also suggest the labels in this dataset follow
clear rules (for example, students with an ATKT are never placed), so real-world placement
data would give lower results.

## Project Structure
```
placement-prediction-ml/
├── placement_prediction.py   # main script
├── placement_pred.sql        # MySQL database and table setup
├── placement_dataset.csv     # dataset
├── requirements.txt
└── README.md
```

## How to Run
1. Install the libraries: `pip install -r requirements.txt`
2. (Optional, for saving predictions) Run `placement_pred.sql` in MySQL, then set your password:
   - Windows: `set DB_PASSWORD=your_password`
   - Mac/Linux: `export DB_PASSWORD=your_password`
3. Run: `python placement_prediction.py`
4. Enter the student details when prompted.

## Sample Output
```
Model evaluation on test data
Accuracy : 0.992
Precision: 1.0
Recall   : 0.889
F1 score : 0.941
Confusion matrix [[TN, FP], [FN, TP]]:
[[232   0]
 [  2  16]]

Placement Prediction: Placed
```
(Input: ENTC, no backlog, CGPA 8.2, 1 internship, 2 projects, aptitude 80,
programming 85, communication 75.)

## Future Improvements
- Compare with other models such as Random Forest
- Cross-validation and hyperparameter tuning
- Web interface using Streamlit or Flask

## Author
Shrilakshmi, B.E. Electronics and Telecommunication Engineering, SPPU, Pune
