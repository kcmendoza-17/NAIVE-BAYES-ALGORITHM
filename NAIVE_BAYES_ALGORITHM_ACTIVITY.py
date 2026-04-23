"1ST NAIVE BAYES ALGORITHM EXAMPLE"

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import make_blobs
from sklearn.naive_bayes import GaussianNB

# Generate dataset
X, y = make_blobs(
    n_samples=300, n_features=2, centers=2, random_state=2, cluster_std=1.5
)

# Plot original data
plt.scatter(X[:, 0], X[:, 1], c=y, s=50, cmap="summer")

# Train Naive Bayes classifier
model_GNB = GaussianNB()
model_GNB.fit(X, y)

# Generate new random points across a rectangular region
rng = np.random.RandomState(0)
Xnew = np.array([-6, -14]) + np.array([14, 18]) * rng.rand(2000, 2)

# Predict labels for new points
ynew = model_GNB.predict(Xnew)

# Plot training data
plt.scatter(X[:, 0], X[:, 1], c=y, s=50, cmap="summer")
lim = plt.axis()

# Plot predictions for new points
plt.scatter(Xnew[:, 0], Xnew[:, 1], c=ynew, s=20, cmap="summer", alpha=0.1)
plt.axis(lim)

# Show the plot
plt.show()

# Probability estimates for last 10 points
yprob = model_GNB.predict_proba(Xnew)
print(yprob[-10:].round(3))


"2ND NAIVE BAYES ALGORITHM EXAMPLE"
import math
import random
import pandas as pd
import numpy as np


def encode_class(mydata):
    classes = []
    for i in range(len(mydata)):
        if mydata[i][-1] not in classes:
            classes.append(mydata[i][-1])
    for i in range(len(classes)):
        for j in range(len(mydata)):
            if mydata[j][-1] == classes[i]:
                mydata[j][-1] = i
    return mydata


def splitting(mydata, ratio):
    train_num = int(len(mydata) * ratio)
    train = []
    test = list(mydata)

    while len(train) < train_num:
        index = random.randrange(len(test))
        train.append(test.pop(index))
    return train, test


def groupUnderClass(mydata):
    data_dict = {}
    for i in range(len(mydata)):
        if mydata[i][-1] not in data_dict:
            data_dict[mydata[i][-1]] = []
        data_dict[mydata[i][-1]].append(mydata[i])
    return data_dict


def MeanAndStdDev(numbers):
    avg = np.mean(numbers)
    stddev = np.std(numbers)
    return avg, stddev


def MeanAndStdDevForClass(mydata):
    info = {}
    data_dict = groupUnderClass(mydata)
    for classValue, instances in data_dict.items():
        info[classValue] = [MeanAndStdDev(attribute) for attribute in zip(*instances)]
    return info


def calculateGaussianProbability(x, mean, stdev):
    epsilon = 1e-10
    expo = math.exp(-(math.pow(x - mean, 2) / (2 * math.pow(stdev + epsilon, 2))))
    return (1 / (math.sqrt(2 * math.pi) * (stdev + epsilon))) * expo


def calculateClassProbabilities(info, test):
    probabilities = {}
    for classValue, classSummaries in info.items():
        probabilities[classValue] = 1
        for i in range(len(classSummaries)):
            mean, std_dev = classSummaries[i]
            x = test[i]
            probabilities[classValue] *= calculateGaussianProbability(x, mean, std_dev)
    return probabilities


def predict(info, test):
    probabilities = calculateClassProbabilities(info, test)
    bestLabel = max(probabilities, key=probabilities.get)
    return bestLabel


def getPredictions(info, test):
    predictions = [predict(info, instance) for instance in test]
    return predictions


def accuracy_rate(test, predictions):
    correct = sum(1 for i in range(len(test)) if test[i][-1] == predictions[i])
    return (correct / float(len(test))) * 100.0


filename = "DIABETES DATASET.csv"
df = pd.read_csv(filename, comment="#")
mydata = df.values.tolist()

mydata = encode_class(mydata)
for i in range(len(mydata)):
    for j in range(len(mydata[i]) - 1):
        mydata[i][j] = float(mydata[i][j])

ratio = 0.7
train_data, test_data = splitting(mydata, ratio)

print("Total number of examples:", len(mydata))
print("Training examples:", len(train_data))
print("Test examples:", len(test_data))

info = MeanAndStdDevForClass(train_data)

predictions = getPredictions(info, test_data)
accuracy = accuracy_rate(test_data, predictions)
print("Accuracy of the model:", accuracy)

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

y_true = [row[-1] for row in test_data]
y_pred = predictions

cm = confusion_matrix(y_true, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot(cmap="Blues")

import matplotlib.pyplot as plt
from sklearn.metrics import precision_score, recall_score, f1_score

actual = [0, 1, 1, 0, 1, 0, 1, 1]
predicted = [0, 1, 0, 0, 1, 0, 1, 0]

precision = precision_score(actual, predicted)
recall = recall_score(actual, predicted)
f1 = f1_score(actual, predicted)

metrics = ["Precision", "Recall", "F1 Score"]
values = [precision, recall, f1]

plt.figure(figsize=(6, 4))
plt.bar(metrics, values, color=["skyblue", "lightgreen", "salmon"])
plt.ylim(0, 1)
plt.title("Precision, Recall, and F1 Score")
plt.ylabel("Score")
for i, v in enumerate(values):
    plt.text(i, v + 0.02, f"{v:.2f}", ha="center", fontweight="bold")

plt.show()


"3RD EXAMPLE OF NAIVE BAYES ALGORITHM"
# Import packages
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

sns.set()

# Import data
training = pd.read_csv(
    "https://raw.githubusercontent.com/selva86/datasets/master/iris_train.csv"
)
test = pd.read_csv(
    "https://raw.githubusercontent.com/selva86/datasets/master/iris_test.csv"
)

# Create the X, Y, Training and Test
xtrain = training.drop("Species", axis=1)
ytrain = training["Species"]
xtest = test.drop("Species", axis=1)
ytest = test["Species"]

# Init the Gaussian Classifier
model = GaussianNB()

# Train the model
model.fit(xtrain, ytrain)

# Predict Output
pred = model.predict(xtest)

# Confusion Matrix
cm = confusion_matrix(ytest, pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=model.classes_)
disp.plot(cmap="Blues")
plt.title("Naive Bayes Confusion Matrix - Iris Dataset")
plt.show()

# Optional: Heatmap version
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=model.classes_,
    yticklabels=model.classes_,
)
plt.xlabel("Predicted")
plt.ylabel("Truth")
plt.title("Naive Bayes Confusion Matrix Heatmap")
plt.show()
