import os
import sys
import json
import numpy as np
import torch
from torchvision import transforms, datasets
from tqdm import tqdm
import matplotlib.pyplot as plt
import torchmetrics
from torchmetrics.classification import MulticlassConfusionMatrix
#from torchsummary import summary
from torchinfo import summary
#from torchsummaryX import summary
from STpar_new import ParST_100,ParST_050,ParST_075
import time
import matplotlib
# Test_Dir = '../data_img/test/'
matplotlib.use('TkAgg')

def reliability_diagram(confidences, predictions, labels, n_bins=8):
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    accuracies = np.zeros(n_bins)
    scores = np.zeros(n_bins)
    counts = np.zeros(n_bins)

    for i in range(len(confidences)):
        c = confidences[i]
        p = predictions[i]
        l = labels[i]
        b = np.digitize(c, bins) - 1
        b = min(b, n_bins - 1)

        scores[b] += c
        accuracies[b] += (p == l)
        counts[b] += 1

    nonzero = counts > 0
    accuracies[nonzero] = accuracies[nonzero] / counts[nonzero]
    scores[nonzero] = scores[nonzero] / counts[nonzero]

    # Plot
    plt.figure(figsize=(6, 6))
    plt.plot(scores, accuracies, marker='o')
    plt.plot([0, 1], [0, 1], '--', color='gray')  # Perfectly calibrated line
    plt.xlabel("Confidence")
    plt.ylabel("Accuracy")
    plt.title("Reliability Diagram")
    plt.grid()
    plt.show()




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

    net = ParST_050(input_size=input_size, hidden_size=hidden_size,
                    num_layers=num_layers, num_classes=num_classes, init_weights=False)
    # load model weights
    model_weight_path = "weight_res_seq/ParSTnew_050_epoch15.pth"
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
    print(next(net.parameters()).device)  # 打印模型的设备
    #summary(net, (3, 9, 9))
    #summary(net, (-1,3, 9, 9)) #torchsummaryX
    summary(net,(32,3,9,9))#torchsummary运行不了 info的summary得到374,410而论文的为965,130(新增输入数据size后，参数量已经和论文一致)

    all_probs = []
    all_preds = []
    all_labels = []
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

            probs = torch.softmax(outputs, dim=1)
            max_conf, _ = probs.max(dim=1)

            all_probs.append(probs.cpu())
            all_preds.append(predict_y.cpu())
            all_labels.append(predict_labels.cpu())

            # acc += torch.eq(predict_y, predict_labels).sum().item()
            test_acc.update(predict_y, predict_labels)
            test_auc.update(outputs, predict_labels)
            test_recall(predict_y, predict_labels)
            test_precision(predict_y, predict_labels)
            test_f1(predict_y, predict_labels)
            test_conf.update(predict_y, predict_labels)
        print(f"用时：{sum(timelist[5:])/len(timelist[5:]):.5f} ")
        print(f"时间分支用时：{sum(timelist2[5:]) / len(timelist2[5:]):.5f} ")

    all_probs = torch.cat(all_probs).numpy()  # shape [N, num_classes]
    all_preds = torch.cat(all_preds).numpy()  # shape [N]
    all_labels = torch.cat(all_labels).numpy()  # shape [N]
    all_confs = all_probs.max(axis=1)  # shape [N]
    reliability_diagram(all_confs, all_preds, all_labels)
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
    test_conf.reset()
    test_f1.reset()

if __name__ == '__main__':
    main()
