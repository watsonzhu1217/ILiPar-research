import os
import sys
import json

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms, datasets
from tqdm import tqdm
from DWpar_new import ParDW_075,ParDW_050,ParDW_100


def main():
    batch_size = 32
    epochs = 15
    num_classes = 5

    transform = transforms.Compose([transforms.ToTensor(),
                                    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])])
    # transform = transforms.Compose([transforms.RandomResizedCrop(16),
    #                                 transforms.RandomHorizontalFlip(),
    #                                 transforms.ToTensor(),
    #                                 transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])])

    #data_root = os.path.abspath(os.path.join(os.getcwd(), "../"))  # get data root path
    current_dir=os.path.abspath(os.getcwd())
    data_root = os.path.dirname(os.path.dirname(current_dir))
    print(data_root)

    #image_path = os.path.join(data_root, "LPN", "data_sequential_img")  # flower data set path
    image_path = os.path.join(data_root, "DataProcessing", "data_sequential_img")  # flower data set path
    print(image_path)
    assert os.path.exists(image_path), "{} path does not exist.".format(image_path)
    print(os.path.join(image_path, "train"))

    train_dataset = datasets.ImageFolder(root=os.path.join(image_path, "train"),
                                         transform=transform)
    train_num = len(train_dataset)
    print(train_dataset.class_to_idx)
    print("训练集数量：",train_num)


    #batch_size大于1时，再用多线程，取b_size值，最多取8; nw即工作的线程数量
    nw = min([os.cpu_count(), batch_size if batch_size > 1 else 0, 8])  # number of workers
    print('Using {} dataloader workers every process'.format(nw))

    train_loader = torch.utils.data.DataLoader(train_dataset,#训练数据加载器
                                               batch_size=batch_size, shuffle=True,#True 随机打乱数据集顺序
                                               num_workers=nw)

    validate_dataset = datasets.ImageFolder(root=os.path.join(image_path, "val"),
                                            transform=transform)
    val_num = len(validate_dataset)
    print("验证集数量：",val_num)
    validate_loader = torch.utils.data.DataLoader(validate_dataset,#验证数据加载器
                                                  batch_size=batch_size, shuffle=False,
                                                  num_workers=nw)

    print("using {} images for training, {} images for validation.".format(train_num,
                                                                           val_num))

    # create model
    net = ParDW_075(num_classes=num_classes, init_weights=True)

    # define loss function 交叉熵损失
    loss_function = nn.CrossEntropyLoss()

    # construct an optimizer 优化器
    params = [p for p in net.parameters() if p.requires_grad]
    optimizer = optim.Adam(params, lr=0.0001)

    best_acc = 0.0 #最佳准确率
    save_dir='weight_res_seq'
    save_path = os.path.join(save_dir,'ParDWnew_100_epoch15_NS.pth') #参数保存位置
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    train_steps = len(train_loader) #训练批次数量
    val_steps = len(validate_loader)
    print("train_steps:",train_steps)
    for epoch in range(epochs):
        # train
        net.train() #训练模式
        running_loss = 0.0 #一个批次的总损失
        acc1 = 0.0
        train_bar = tqdm(train_loader, file=sys.stdout)
        for step, data in enumerate(train_bar):#每个data分配一个索引
            images, labels = data
            optimizer.zero_grad()#清零梯度缓存
            logits = net(images)#计算网络输出
            loss = loss_function(logits, labels)#计算损失
            train_y = torch.max(logits, dim=1)[1]
            acc1 += torch.eq(train_y, labels).sum().item()
            loss.backward()#反向传播
            optimizer.step()#更新模型参数

            # print statistics
            running_loss += loss.item()

            train_bar.desc = "train epoch[{}/{}] loss:{:.4f}".format(epoch + 1,
                                                                     epochs,
                                                                     loss)

        train_acc = acc1 / train_num
        # validate
        net.eval() #验证模式
        running_loss_val = 0.0
        acc = 0.0  # accumulate accurate number / epoch
        #net.switch_to_deploy()
        with torch.no_grad():#不更新参数
            val_bar = tqdm(validate_loader, file=sys.stdout)
            for val_data in val_bar:
                val_images, val_labels = val_data
                outputs = net(val_images)
                # loss = loss_function(outputs, test_labels)
                loss = loss_function(outputs, val_labels)
                running_loss_val += loss.item()
                predict_y = torch.max(outputs, dim=1)[1]
                acc += torch.eq(predict_y, val_labels).sum().item()#计算预测正确的数量

                val_bar.desc = "valid epoch[{}/{}]".format(epoch + 1,
                                                           epochs)
        val_accurate = acc / val_num
        print('[epoch %d] train_loss: %.4f  train_accuracy: %.4f val_loss: %.4f val_accuracy: %.4f' %
              (epoch + 1, running_loss / train_steps, train_acc, running_loss_val / val_steps, val_accurate))

        if val_accurate > best_acc:#若新模型参数效果更佳则更新保存的参数数据
            best_acc = val_accurate
            #torch.save(net.state_dict(), save_path)

    print('Finished Training')

if __name__ == '__main__':
    main()
