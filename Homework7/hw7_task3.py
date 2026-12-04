import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

data = np.loadtxt('../datasets/diabetes.csv', delimiter=',', skiprows=1)
[n,p] = np.shape(data)

# training data
num_train = int(0.5*n)
sample_train = data[0:num_train,0:-1]
label_train = data[0:num_train,-1]
# testing data
num_test = int(0.5*n)
sample_test = data[n-num_test:,0:-1]
label_test = data[n-num_test:,-1]

for act in ['identity', 'logistic', 'tanh', 'relu']:
    model = MLPClassifier(hidden_layer_sizes=(16,)*3, activation=act, max_iter=2000, random_state=0)
    model.fit(sample_train, label_train)
    er_train = 1 - accuracy_score(label_train, model.predict(sample_train))
    er_test = 1 - accuracy_score(label_test, model.predict(sample_test))
    print(act, er_train, er_test)
