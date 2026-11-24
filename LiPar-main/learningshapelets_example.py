import os
os.environ["OMP_NUM_THREADS"] = "1"

'''Learningshapelets+torch网络
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import Adam
from pyts.classification import LearningShapelets
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# 加载数据集
data = pd.read_csv('time_series_data.csv')
X = data.iloc[:, :-1].values
y = data.iloc[:, -1].values

# 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 使用LearningShapelets提取特征
shapelet_model = LearningShapelets(n_shapelets=3, verbose=0)
X_train_shapelets = shapelet_model.fit_transform(X_train, y_train)
X_test_shapelets = shapelet_model.transform(X_test)

# 转换为PyTorch张量
X_train_tensor = torch.tensor(X_train_shapelets, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train, dtype=torch.long)
X_test_tensor = torch.tensor(X_test_shapelets, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test, dtype=torch.long)

# 定义PyTorch神经网络模型
class SimpleNN(nn.Module):
    def __init__(self, input_size, num_classes):
        super(SimpleNN, self).__init__()
        self.fc1 = nn.Linear(input_size, 64)
        self.fc2 = nn.Linear(64, num_classes)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# 初始化模型、损失函数和优化器
model = SimpleNN(input_size=X_train_shapelets.shape[1], num_classes=len(np.unique(y)))
criterion = nn.CrossEntropyLoss()
optimizer = Adam(model.parameters(), lr=0.001)

# 训练模型
num_epochs = 100
for epoch in range(num_epochs):
    model.train()
    optimizer.zero_grad()
    outputs = model(X_train_tensor)
    loss = criterion(outputs, y_train_tensor)
    loss.backward()
    optimizer.step()

# 评估模型
model.eval()
with torch.no_grad():
    test_outputs = model(X_test_tensor)
    _, predicted = torch.max(test_outputs, 1)
    accuracy = accuracy_score(y_test, predicted.numpy())
    print("Test Accuracy:", accuracy)
'''

import numpy as np
import pandas as pd
import pyts
from pyts.classification import LearningShapelets
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from pyts.classification import LearningShapelets
import pickle
'''
# 加载数据集
data = pd.read_csv('test_data.csv')  # 确保文件路径正确

# 特征和标签
X = data.iloc[:, :-1].values  # 所有行，去掉最后一列
y = data.iloc[:, -1].values    # 所有行，最后一列是标签
'''

X = [[1, 2, 2, 1, 2, 3, 2],
    [0, 2, 0, 2, 0, 2, 3],
     [0, 1, 2, 2, 1, 2, 2]]
y = [0, 1, 0]
'''
clf = LearningShapelets(random_state=42, tol=0.01)
clf.fit(X, y)
test_coef_path=open("test_coef_path.pickle","wb")
pickle.dump(clf,test_coef_path)
'''
test_coef_path=open("test_coef_path.pickle","rb")
clf=pickle.load(test_coef_path)
print(clf.shapelets_)
print(clf.coef_)
print(clf.coef_.shape)
x_p=X#预测时也要是输入二维
y_p=clf.predict(x_p)
print(y_p)
y_pro=clf.predict_proba(x_p)
print(y_pro)
#print(pyts.__file__)


