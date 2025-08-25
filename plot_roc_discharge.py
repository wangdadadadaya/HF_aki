import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, confusion_matrix
import os
import pandas as pd
# 设置全局字体为Times New Roman (Roman字体)
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['font.size'] = 20

# 定义评估指标计算函数
def calculate_metrics(y_true, y_pred_proba, threshold):
    """计算给定阈值下的敏感性、特异性、PPV和NPV"""
    y_pred = (y_pred_proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    # 敏感性(召回率)
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    # 特异性
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    # 阳性预测值(精确率)
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    # 阴性预测值
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0

    return sensitivity, specificity, ppv, npv

# 设置全局字体为Times New Roman (Roman字体)
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['font.size'] = 12

# 直接读取各stage的文件
# Stage 1
y_pred_stage1 = np.load(
    r"E:\科研\心肾综合征\main_project\predict_result_discharge/test_y_pred_proba_12_aki_discharge_0.8283051252365112.npy")
y_true_stage1 = np.load(
    r"E:\科研\心肾综合征\main_project\predict_result_discharge/test_y_true_12_aki_discharge_0.8283051252365112.npy")

# Stage 2
y_pred_stage2 = np.load(
    r"E:\科研\心肾综合征\main_project\predict_result_discharge/test_y_pred_proba_24_aki_discharge_0.8159147500991821.npy")
y_true_stage2 = np.load(
    r"E:\科研\心肾综合征\main_project\predict_result_discharge/test_y_true_24_aki_discharge_0.8159147500991821.npy")

# Stage 3
y_pred_stage3 = np.load(
    r"E:\科研\心肾综合征\main_project\predict_result_discharge/test_y_pred_proba_48_aki_discharge_0.8287342190742493.npy")
y_true_stage3 = np.load(
    r"E:\科研\心肾综合征\main_project\predict_result_discharge/test_y_true_48_aki_discharge_0.8287342190742493.npy")

# Stage 3
y_pred_stage4 = np.load(
    r"E:\科研\心肾综合征\main_project\predict_result_discharge/test_y_pred_proba_72_aki_discharge_0.8050795793533325.npy")
y_true_stage4 = np.load(
    r"E:\科研\心肾综合征\main_project\predict_result_discharge/test_y_true_72_aki_discharge_0.8050795793533325.npy")

# 计算各stage的ROC曲线
fpr1, tpr1, _ = roc_curve(y_true_stage1, y_pred_stage1)
roc_auc1 = auc(fpr1, tpr1)

fpr2, tpr2, _ = roc_curve(y_true_stage2, y_pred_stage2)
roc_auc2 = auc(fpr2, tpr2)

fpr3, tpr3, _ = roc_curve(y_true_stage3, y_pred_stage3)
roc_auc3 = auc(fpr3, tpr3)

fpr4, tpr4, _ = roc_curve(y_true_stage4, y_pred_stage4)
roc_auc4 = auc(fpr4, tpr4)
results = []
y_true_list = [y_true_stage1,y_true_stage2,y_true_stage3,y_true_stage4]
y_pred_list = [y_pred_stage1,y_pred_stage2,y_pred_stage3,y_pred_stage4]
prefix_list = [12,24,48,72]# # 计算不同阈值下的指标
roc_auc_list = [roc_auc1,roc_auc2,roc_auc3,roc_auc4]
fpr_list = [fpr1,fpr2,fpr3,fpr4]
tpr_list = [tpr1,tpr2,tpr3,tpr4]
plt.figure(figsize=(8, 6))

plt.plot([0, 1], [0, 1], 'k--')  # 绘制对角线
for i in list(range(4)):
    sensitivity, specificity, ppv, npv = calculate_metrics(y_true_list[i], y_pred_list[i], 0.5)

    results.append({
        'prefix': prefix_list[i],
        'duration': 'discharge',
        'AUC': roc_auc_list[i],
        'Sensitivity': sensitivity,
        'Specificity': specificity,
        'PPV': ppv,
        'NPV': npv
    })
    plt.plot(fpr_list[i], tpr_list[i], label=f'pre {prefix_list[i]}h data predict discharge (AUC = {roc_auc_list[i]:.3f})')
# 设置刻度字体大小
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.xlabel('False Positive Rate', fontname='Times New Roman', fontsize=20)
plt.ylabel('True Positive Rate', fontname='Times New Roman', fontsize=20)
# plt.title('Receiver Operating Characteristic by AKI Stage',
#           fontname='Times New Roman', fontsize=14, fontweight='bold')

# 设置图例
legend = plt.legend(loc="lower right", prop={'family': 'Times New Roman', 'size': 18})

plt.savefig(f"test_y_pred_proba_aki_discharge.png", dpi=600)
plt.show()
plt.close()

# 将结果转换为DataFrame并打印
results_df = pd.DataFrame(results)
# 格式化输出，保留3位小数
print(results_df.round(3).to_string(index=False))

# 可选：保存结果到CSV文件
results_df.to_csv(f"evaluation_metrics_discharge.csv", index=False)
