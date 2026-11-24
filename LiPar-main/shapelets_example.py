import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import numpy as np
from pyts.transformation import shapelet_transform
from pyts.classification import learning_shapelets

# 示例数据集
class TimeSeriesDataset(Dataset):
    def __init__(self, data, labels):
        self.data = data
        self.labels = labels

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return torch.tensor(self.data[idx], dtype=torch.float32), torch.tensor(self.labels[idx], dtype=torch.long)


# Shapelet层，用于提取 Shapelets
class ShapeletTransform(nn.Module):
    def __init__(self, num_shapelets, shapelet_length, time_series_length):
        super(ShapeletTransform, self).__init__()
        self.num_shapelets = num_shapelets
        self.shapelet_length = shapelet_length
        # 初始化 shapelets 为可学习参数
        self.shapelets = nn.Parameter(torch.randn(num_shapelets, shapelet_length))
        self.time_series_length = time_series_length

    def forward(self, x):
        batch_size = x.size(0)
        num_time_points = x.size(1)

        # 计算每个 shapelet 与每个时间序列片段的距离
        distances = torch.empty(batch_size, self.num_shapelets, num_time_points - self.shapelet_length + 1)

        for i in range(num_time_points - self.shapelet_length + 1):
            subseries = x[:, i:i + self.shapelet_length]
            dist = torch.norm(subseries.unsqueeze(1) - self.shapelets.unsqueeze(0), dim=2)
            distances[:, :, i] = dist

        # 返回最小的距离作为 shapelet 特征
        min_distances, _ = torch.min(distances, dim=2)
        return min_distances


# Shapelet 分类器
class ShapeletClassifier(nn.Module):
    def __init__(self, num_shapelets, shapelet_length, time_series_length, num_classes):
        super(ShapeletClassifier, self).__init__()
        self.shapelet_transform = ShapeletTransform(num_shapelets, shapelet_length, time_series_length)
        self.fc = nn.Linear(num_shapelets, num_classes)

    def forward(self, x):
        # print('y.size=', y.size())
        shapelet_features = self.shapelet_transform(x)
        print('x.size=', x.shape)
        print('shapelet_features.size()=',shapelet_features.shape)
        # x.size = torch.Size([32, 100])
        # shapelet_features.size() = torch.Size([32, 10]) 10表示num_shapelets
        output = self.fc(shapelet_features)
        return output


# 生成示例数据
time_series_length = 100
num_shapelets = 10
shapelet_length = 10
num_classes = 2
batch_size = 32

# 随机生成一些示例时间序列数据（每个样本为长度为100的序列）
data = np.random.randn(1000, time_series_length)
labels = np.random.randint(0, num_classes, 1000)
print('data.size=', data.shape)
print('labels.size=', labels.shape)
# data.size= (1000, 100)
# labels.size= (1000,)

# 构建数据加载器
dataset = TimeSeriesDataset(data, labels)
train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

# 初始化模型
model = ShapeletClassifier(num_shapelets=num_shapelets,
                           shapelet_length=shapelet_length,
                           time_series_length=time_series_length,
                           num_classes=num_classes)

# 定义损失函数和优化器
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 训练模型
epochs = 10
for epoch in range(epochs):
    model.train()
    running_loss = 0.0
    for i, (inputs, targets) in enumerate(train_loader):
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        if i % 10 == 9:
            print(f"[Epoch {epoch + 1}, Batch {i + 1}] loss: {running_loss / 10:.3f}")
            running_loss = 0.0

print("Finished Training")
