import  torch, os
import  numpy as np
from    omniglotNShot import OmniglotNShot
import  argparse

from    meta import Meta
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import seaborn as sns   # 可選，更好看的熱圖


def main(args):

    torch.manual_seed(222)
    torch.cuda.manual_seed_all(222)
    np.random.seed(222)
    
    test_accuracies = []

    print(args)

    config = [
        ('conv2d', [64, 1, 3, 3, 2, 0]),
        ('relu', [True]),
        ('bn', [64]),
        ('conv2d', [64, 64, 3, 3, 2, 0]),
        ('relu', [True]),
        ('bn', [64]),
        ('conv2d', [64, 64, 3, 3, 2, 0]),
        ('relu', [True]),
        ('bn', [64]),
        ('conv2d', [64, 64, 2, 2, 1, 0]),
        ('relu', [True]),
        ('bn', [64]),
        ('flatten', []),
        ('linear', [args.n_way, 64])
    ]

    device = torch.device('cuda')
    #device = torch.device('cpu')       # 使用cpu进行训练
    maml = Meta(args, config).to(device)

    tmp = filter(lambda x: x.requires_grad, maml.parameters())
    num = sum(map(lambda x: np.prod(x.shape), tmp))
    print(maml)
    print('Total trainable tensors:', num)
    
    def plot_confusion_matrix(true_labels, pred_labels, n_way, step):
      cm = confusion_matrix(true_labels, pred_labels, labels=range(n_way))
      
      plt.figure(figsize=(8, 6))
      sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
      plt.title(f'Confusion Matrix - Step {step}')
      plt.ylabel('True Label')
      plt.xlabel('Predicted Label')
      plt.savefig(f'confusion_matrix_step_{step}.png')
      plt.close()
      
    def visualize_sample_predictions(x_spt, y_spt, x_qry, y_qry, pred_labels, n_way, step):
      """可视化部分样本的预测结果"""
      fig, axes = plt.subplots(2, 5, figsize=(15, 6))
      
      for i in range(min(5, len(x_qry))):  # 显示前5个样本
          # 支持集样本
          ax1 = axes[0, i]
          sample_img = x_spt[i].cpu().squeeze().numpy()
          ax1.imshow(sample_img, cmap='gray')
          ax1.set_title(f'Support: {y_spt[i].item()}')
          ax1.axis('off')
          
          # 查询集样本
          ax2 = axes[1, i]
          query_img = x_qry[i].cpu().squeeze().numpy()
          ax2.imshow(query_img, cmap='gray')
          true_label = y_qry[i].item()
          pred_label = pred_labels[i]
          color = 'green' if true_label == pred_label else 'red'
          ax2.set_title(f'Query: True={true_label}, Pred={pred_label}', color=color)
          ax2.axis('off')
      
      plt.tight_layout()
      plt.savefig(f'sample_predictions_step_{step}.png')
      plt.close()
      
    def plot_accuracy_curve(train_accs, test_accs, step):
      """绘制训练和测试准确率曲线"""
      plt.figure(figsize=(10, 6))
      
      steps = list(range(0, step + 1, 500))
      if len(steps) > len(test_accs):
          steps = steps[:len(test_accs)]
      
      plt.plot(steps, test_accs, 'b-', label='Test Accuracy', marker='o')
      plt.xlabel('Training Steps')
      plt.ylabel('Accuracy')
      plt.title('Model Performance Over Time')
      plt.legend()
      plt.grid(True)
      plt.savefig('accuracy_curve.png')
      plt.close()


    db_train = OmniglotNShot("/root/autodl-tmp/omniglot/",
                       batchsz=args.task_num,
                       n_way=args.n_way,
                       k_shot=args.k_spt,
                       k_query=args.k_qry,
                       imgsz=args.imgsz)

    for step in range(args.epoch):

        x_spt, y_spt, x_qry, y_qry = db_train.next()
        # x_spt, y_spt, x_qry, y_qry = torch.from_numpy(x_spt).to(device), torch.from_numpy(y_spt).to(device), \
        #                              torch.from_numpy(x_qry).to(device), torch.from_numpy(y_qry).to(device)

        x_spt, y_spt, x_qry, y_qry = (torch.from_numpy(x_spt).to(device),
                                        torch.from_numpy(y_spt).long().to(device),
                                        torch.from_numpy(x_qry).to(device),
                                        torch.from_numpy(y_qry).long().to(device))

        # set traning=True to update running_mean, running_variance, bn_weights, bn_bias
        accs = maml(x_spt, y_spt, x_qry, y_qry)

        if step % 50 == 0:
            print('step:', step, '\ttraining acc:', accs)

        if step % 500 == 0:
            accs = []
            
            all_true_labels = []
            all_pred_labels = []

            # 运行1000个测试任务
            for _ in range(1000//args.task_num):
                # test
                x_spt, y_spt, x_qry, y_qry = db_train.next('test')
                # x_spt, y_spt, x_qry, y_qry = torch.from_numpy(x_spt).to(device), torch.from_numpy(y_spt).to(device), \
                #                              torch.from_numpy(x_qry).to(device), torch.from_numpy(y_qry).to(device)

                # 转换为PyTorch张量
                x_spt, y_spt, x_qry, y_qry = (torch.from_numpy(x_spt).to(device),
                                                torch.from_numpy(y_spt).long().to(device),
                                                torch.from_numpy(x_qry).to(device),
                                                torch.from_numpy(y_qry).long().to(device))

                # split to single task each time
                for x_spt_one, y_spt_one, x_qry_one, y_qry_one in zip(x_spt, y_spt, x_qry, y_qry):
                    # 单个任务微调
                    test_acc, pred_labels = maml.finetunning(x_spt_one, y_spt_one, x_qry_one, y_qry_one)
                    accs.append( test_acc )
                    
                    # 收集预测结果
                    all_true_labels.extend(y_qry_one.cpu().numpy())
                    all_pred_labels.extend(pred_labels)
                    
             # 绘制混淆矩阵
            plot_confusion_matrix(all_true_labels, all_pred_labels, args.n_way, step)
            
            # [b, update_step+1]
            accs = np.array(accs).mean(axis=0).astype(np.float16)
            print('Test acc:', accs)
            
            # 记录测试准确率
            test_accuracies.append(accs[-1])
            # 绘制准确率曲线
            plot_accuracy_curve([], test_accuracies, step)
            
#            # 对最后一个批次进行详细可视化
#            visualize_sample_predictions(x_spt[0][0], y_spt[0][0], x_qry[0][0], y_qry[0][0], 
#                               all_pred_labels[-len(x_qry[0][0]):], args.n_way, step)
                               
            # 修改调用代码，传递整个任务而不是单个样本
            visualize_sample_predictions(x_spt[0], y_spt[0], x_qry[0], y_qry[0], 
                           all_pred_labels[-len(y_qry[0]):], args.n_way, step)
            



if __name__ == '__main__':

    argparser = argparse.ArgumentParser()
    argparser.add_argument('--epoch', type=int, help='epoch number', default=40000)     # 总迭代次数
    argparser.add_argument('--n_way', type=int, help='n way', default=5)                # 5 分类
    argparser.add_argument('--k_spt', type=int, help='k shot for support set', default=1)   # 1-shot
    argparser.add_argument('--k_qry', type=int, help='k shot for query set', default=15)    # 每类 15 查询样本
    argparser.add_argument('--imgsz', type=int, help='imgsz', default=28)           # 图像尺寸 28
    argparser.add_argument('--imgc', type=int, help='imgc', default=1)
    argparser.add_argument('--task_num', type=int, help='meta batch size, namely task num', default=128)     # 任务批次 32->64
    argparser.add_argument('--meta_lr', type=float, help='meta-level outer learning rate', default=1e-3)    # 外循环学习率
    argparser.add_argument('--update_lr', type=float, help='task-level inner update learning rate', default=0.4)    # 训练内学习率
    argparser.add_argument('--update_step', type=int, help='task-level inner update steps', default=5)              # 训练内循环步数
    argparser.add_argument('--update_step_test', type=int, help='update steps for finetunning', default=10)         # 测试内循环步数


    args = argparser.parse_args()

    main(args)
