import numpy as np
import matplotlib.pyplot as plt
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

k_values = [1,2,8,64,512]

er_train_k = []
er_test_k = []
for k in k_values:
    model = MLPClassifier(hidden_layer_sizes=(k,)*5, activation='relu', max_iter=2000, random_state=0)
    model.fit(sample_train, label_train)
    er_train = 1 - accuracy_score(label_train, model.predict(sample_train))
    er_test = 1 - accuracy_score(label_test, model.predict(sample_test))
    er_train_k.append(er_train)
    er_test_k.append(er_test)

plt.figure()
plt.plot(k_values,er_train_k, label='Training Error')
plt.plot(k_values,er_test_k, label='Testing Error')
plt.xlabel('k value')
plt.ylabel('Classification Error')
plt.legend()
plt.show()
