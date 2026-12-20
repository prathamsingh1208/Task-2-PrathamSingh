# decodelabs_task
Iris flower classification using K-Nearest Neighbors in Python and scikit-learn, with an 80/20 train-test split, feature scaling, and evaluation by accuracy, confusion matrix and F1 score.
Data Classification using KNN

DecodeLabs AI Internship (Batch 2026) - Project 2

Name: YOUR NAME HERE

About the project

This project classifies iris flowers into three species (setosa, versicolor, virginica) from four measurements: sepal length, sepal width, petal length and petal width. I used the K-Nearest Neighbors (KNN) algorithm from scikit-learn.

Files
File	What it is
iris_classifier.py for	Main code
requirements.txt for	Libraries needed
output.txt	Output from my run
confusion_matrix.png	Confusion matrix picture
How to run
Install Python 3.8 or higher
Install the libraries: pip install -r requirements.txt
Run the program: python iris_classifier.py
What the code does
Loads the Iris dataset (150 samples, 4 features, 3 classes)
Splits it into 80% training and 20% testing data
Scales the features with StandardScaler
Tries different values of k with cross validation and picks the best one
Trains the KNN model
Predicts on the test data
Prints accuracy, F1 score, confusion matrix and classification report
Predicts the species of one new flower
Results
Selected k: 5
Accuracy: 93.3% (28 of 30 test flowers correct)
F1 score: 0.93

Confusion Matrix

Setosa was classified perfectly. The only mistakes were two virginica flowers predicted as versicolor, which makes sense because these two species look alike.

What I learned
KNN uses distance, so the features must be scaled
The test data should never be used for training or for choosing k
Accuracy alone is not enough, so I also looked at the confusion matrix and F1 score
Very small k like 1 can overfit the data
Tools used

Python, scikit-learn, matplotlib
