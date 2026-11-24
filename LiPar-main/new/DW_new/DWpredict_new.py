import os
import sys
import json

import torch
from torchvision import transforms, datasets
from tqdm import tqdm
import matplotlib.pyplot as plt
import torchmetrics
from torchmetrics.classification import MulticlassConfusionMatrix
#from torchsummary import summary
from torchinfo import summary
from DWpar_new import ParDW_075,ParDW_050,ParDW_100
import time
# Test_Dir = '../data_sequential_img/test/'


def main():
    batch_size = 32
    num_classes = 5

    transform = transforms.Compose([transforms.ToTensor(),
                                    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])])
    # transform = transforms.Compose([transforms.RandomResizedCrop(16),
    #                                 transforms.RandomHorizontalFlip(),
    #                                 transforms.ToTensor(),
    #                                 transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])])

    #data_root = os.path.abspath(os.path.join(os.getcwd(), "../"))  # get data root path
    current_dir = os.path.abspath(os.getcwd())
    data_root = os.path.dirname(os.path.dirname(current_dir))
    #image_path = os.path.join(data_root, "LPN", "data_sequential_img")
    image_path = os.path.join(data_root, "DataProcessing", "data_sequential_img")  # flower data set path
    print(image_path)
    assert os.path.exists(image_path), "{} path does not exist.".format(image_path)

    nw = min([os.cpu_count(), batch_size if batch_size > 1 else 0, 8])  # number of workers
    print('Using {} dataloader workers every process'.format(nw))

    predict_dataset = datasets.ImageFolder(root=os.path.join(image_path, "test"),
                                            transform=transform)
    predict_num = len(predict_dataset)
    print("预测数量:",predict_num)
    predict_loader = torch.utils.data.DataLoader(predict_dataset,
                                                  batch_size=batch_size, shuffle=True,
                                                  num_workers=nw)
    print(predict_loader)

    #创建模型 新增device
    net = ParDW_075(num_classes=num_classes)
    # load model weights
    model_weight_path = "weight_res_seq/ParDWnew_075_epoch15_NS.pth"
    net.load_state_dict(torch.load(model_weight_path))

    net.switch_to_deploy()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')#将模型移到GPU上
    net = net.to(device)

    net.eval()#不更新参数
    # acc = 0.0  # accumulate accurate number / epoch
    #指标初始化 新增task参数
    test_acc = torchmetrics.Accuracy(task='multiclass', num_classes=num_classes).to(device)#计算模型准确率
    test_recall = torchmetrics.Recall(task='multiclass', average='none', num_classes=num_classes).to(device)#计算模型召回率
    test_precision = torchmetrics.Precision(task='multiclass', average='none', num_classes=num_classes).to(device)#计算模型在精确率
    test_f1 = torchmetrics.F1Score(task='multiclass', average='none', num_classes=num_classes).to(device)#计算模型F1分数
    test_auc = torchmetrics.AUROC(task='multiclass', average="macro", num_classes=num_classes).to(device)#计算模型AUC值
    test_conf = MulticlassConfusionMatrix(num_classes=5).to(device)#生成多分类混淆矩阵
    print(next(net.parameters()).device)  # 打印模型的设备
    #print(inputs.device)  # 打印输入数据的设备
    summary(net,(32,3,9,9))#torchinfo的summary 输出结果参数量与torchsummary相同
    #summary(net, input_size=(3, 9, 9))#打印模型各层名称、输出形状、参数数量等信息

    with torch.no_grad():
        starttime = torch.cuda.Event(enable_timing=True)
        endtime = torch.cuda.Event(enable_timing=True)
        timelist = []
        timelist2=[]
        predict_bar = tqdm(predict_loader, file=sys.stdout)
        for predict_data in predict_bar:
            predict_images, predict_labels = predict_data
            predict_images, predict_labels = predict_images.to(device), predict_labels.to(device)

            starttime.record()
            outputs,timetime = net(predict_images)
            endtime.record()
            endtime.synchronize()
            timelist.append(starttime.elapsed_time(endtime))
            timelist2.append(timetime)

            # loss = loss_function(outputs, test_labels)
            predict_y = torch.max(outputs, dim=1)[1]
            # acc += torch.eq(predict_y, predict_labels).sum().item()
            test_acc(predict_y, predict_labels)
            test_auc.update(outputs, predict_labels)
            test_recall(predict_y, predict_labels)
            test_precision(predict_y, predict_labels)
            test_f1(predict_y, predict_labels)
            test_conf.update(predict_y, predict_labels)
        print(f"用时：{sum(timelist[5:])/len(timelist[5:]):.5f} ")
        print(f"时间分支用时：{sum(timelist2[5:]) / len(timelist2[5:]):.5f} ")

    # predict_accurate = acc / predict_num
    total_acc = test_acc.compute()
    total_recall = test_recall.compute()
    total_precision = test_precision.compute()
    total_auc = test_auc.compute()
    total_f1 = test_f1.compute()
    total_conf = test_conf.compute()

    # print('predict_accuracy: %.4f' %(predict_accurate))

    print("torch metrics acc:", total_acc)
    print("recall of every test dataset class: ", total_recall)
    print("precision of every test dataset class: ", total_precision)
    print("F1-score of every test dataset class: ", total_f1)
    print("auc:", total_auc.item())
    print("confusion metrics:", total_conf)

    # 清空计算对象
    test_precision.reset()
    test_acc.reset()
    test_recall.reset()
    test_auc.reset()
    test_f1.reset()
    test_conf.reset()

if __name__ == '__main__':
    main()
