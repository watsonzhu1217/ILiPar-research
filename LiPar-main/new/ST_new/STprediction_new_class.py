import os
import sys
import json

import torch
from torchvision import transforms, datasets
from tqdm import tqdm
import matplotlib.pyplot as plt
import torchmetrics
from torchmetrics.classification import MulticlassConfusionMatrix
from torchmetrics.classification import MulticlassAccuracy
#from torchsummary import summary
from torchinfo import summary
#from torchsummaryX import summary
from STpar_new import ParST_100,ParST_050,ParST_075
import time

def main():
    batch_size = 32
    num_classes = 5
    input_size = 9
    hidden_size = 32
    num_layers = 2

    # device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    transform = transforms.Compose([transforms.ToTensor(),
                                    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])])
    # transform = transforms.Compose([transforms.RandomResizedCrop(16),
    #                                 transforms.RandomHorizontalFlip(),
    #                                 transforms.ToTensor(),
    #                                 transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])])

    current_dir = os.path.abspath(os.getcwd())
    data_root = os.path.dirname(os.path.dirname(current_dir))
    print(data_root)

    #image_path = os.path.join(data_root, "LPN", "data_sequential_img")
    image_path = os.path.join(data_root, "DataProcessing", "data_sequential_img")  # flower data set path
    print(image_path)
    assert os.path.exists(image_path), "{} path does not exist.".format(image_path)

    nw = min([os.cpu_count(), batch_size if batch_size > 1 else 0, 8])  # number of workers
    print('Using {} dataloader workers every process'.format(nw))

    predict_dataset = datasets.ImageFolder(root=os.path.join(image_path, "test"),
                                            transform=transform)
    predict_num = len(predict_dataset)
    predict_loader = torch.utils.data.DataLoader(predict_dataset,
                                                  batch_size=batch_size, shuffle=True,
                                                  num_workers=nw)
    print(predict_loader)

    net = ParST_100(input_size=input_size, hidden_size=hidden_size,
                    num_layers=num_layers, num_classes=num_classes, init_weights=False)
    # load model weights
    model_weight_path = "weight_res_seq/ParSTnew_100_epoch15.pth"
    net.load_state_dict(torch.load(model_weight_path,map_location=torch.device('cuda:0')))
    net.switch_to_deploy()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')#将模型移到GPU上
    print(device)
    net = net.to(device)

    net.eval()
    # acc = 0.0  # accumulate accurate number / epoch
    test_acc = torchmetrics.Accuracy(task='multiclass', num_classes=num_classes).to(device)
    test_recall = torchmetrics.Recall(task='multiclass',average='none', num_classes=num_classes).to(device)
    test_precision = torchmetrics.Precision(task='multiclass',average='none', num_classes=num_classes).to(device)
    test_f1 = torchmetrics.F1Score(task='multiclass',average='none', num_classes=num_classes).to(device)
    test_auc = torchmetrics.AUROC(task='multiclass',average="macro", num_classes=num_classes).to(device)
    test_conf = MulticlassConfusionMatrix(num_classes=5).to(device)

    test_mulclass_acc = MulticlassAccuracy(num_classes=5,average='none').to(device)#各类攻击的准确率
    test_mulclass_auc = torchmetrics.AUROC(task='multiclass', average="none", num_classes=num_classes).to(device)  # 各类攻击的auc

    print(next(net.parameters()).device)  # 打印模型的设备
    #summary(net, (3, 9, 9))
    #summary(net, (-1,3, 9, 9)) #torchsummaryX
    summary(net,(32,3,9,9))#torchsummary运行不了 info的summary得到374,410而论文的为965,130(新增输入数据size后，参数量已经和论文一致)

    with torch.no_grad():
        starttime = torch.cuda.Event(enable_timing=True)
        endtime = torch.cuda.Event(enable_timing=True)
        timelist = []
        timelist2 = []
        predict_bar = tqdm(predict_loader, file=sys.stdout)
        for predict_data in predict_bar:
            predict_images, predict_labels = predict_data
            #print('predict_images.size()=',predict_images.size())
            predict_images, predict_labels = predict_images.to(device), predict_labels.to(device)

            starttime.record()
            outputs,timetime = net(predict_images)
            endtime.record()
            endtime.synchronize()
            timelist.append(starttime.elapsed_time(endtime))
            timelist2.append(timetime)

            # loss = loss_function(outputs, test_labels)
            # predict_images.size() = torch.Size([32, 3, 9, 9]) 重要！！
            # self.input_size = 9
            # x.size = torch.Size([32, 3, 9, 9])
            # y.size = torch.Size([32, 27, 9])
            predict_y = torch.max(outputs, dim=1)[1]
            # acc += torch.eq(predict_y, predict_labels).sum().item()
            test_acc.update(predict_y, predict_labels)
            test_auc.update(outputs, predict_labels)
            test_recall(predict_y, predict_labels)
            test_precision(predict_y, predict_labels)
            test_f1(predict_y, predict_labels)
            test_conf.update(predict_y, predict_labels)

            test_mulclass_acc.update(predict_y, predict_labels)#各类攻击的准确率
            test_mulclass_auc.update(outputs, predict_labels)

        print(f"用时：{sum(timelist[5:])/len(timelist[5:]):.5f} ")
        print(f"时间分支用时：{sum(timelist2[5:]) / len(timelist2[5:]):.5f} ")

    # predict_accurate = acc / predict_num
    total_acc = test_acc.compute()
    total_recall = test_recall.compute()
    total_precision = test_precision.compute()
    total_auc = test_auc.compute()
    total_f1 = test_f1.compute()
    total_conf = test_conf.compute()

    mulclass_acc = test_mulclass_acc.compute()
    mulclass_auc = test_mulclass_auc.compute()

    # print('predict_accuracy: %.4f' %(predict_accurate))
    print("torch metrics acc:", total_acc)
    print("recall of every test dataset class: ", total_recall)
    print("precision of every test dataset class: ", total_precision)
    print("F1-score of every test dataset class: ", total_f1)
    print("auc:", total_auc.item())
    print("confusion metrics:", total_conf)
    class_names = predict_dataset.classes
    for i, acc in enumerate(mulclass_acc):
        print(f"Class '{class_names[i]}': Accuracy = {acc.item():.4f}")
    for i, auc in enumerate(mulclass_auc):
        print(f"Class '{class_names[i]}': AUC = {auc.item()}")

    # 从混淆矩阵计算FNR和FPR
    conf_matrix = total_conf.cpu().numpy()
    num_classes = conf_matrix.shape[0]

    fnr_list = []
    fpr_list = []

    for i in range(num_classes):
        TP = conf_matrix[i, i]
        FN = conf_matrix[i, :].sum() - TP
        FP = conf_matrix[:, i].sum() - TP
        TN = conf_matrix.sum() - (TP + FP + FN)
        FNR = FN / (TP + FN) if (TP + FN) > 0 else 0.0
        FPR = FP / (FP + TN) if (FP + TN) > 0 else 0.0
        fnr_list.append(round(FNR, 4))
        fpr_list.append(round(FPR, 4))
    print("FNR of each class:", fnr_list)
    print("FPR of each class:", fpr_list)

    # 清空计算对象
    test_precision.reset()
    test_acc.reset()
    test_recall.reset()
    test_auc.reset()
    test_conf.reset()
    test_f1.reset()

    test_mulclass_acc.reset()
    test_mulclass_auc.reset()

if __name__ == '__main__':
    main()