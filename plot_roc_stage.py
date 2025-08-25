import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
from sklearn.utils import resample
from scipy import stats
import matplotlib

# 设置全局字体为Times New Roman (Roman字体)
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['font.size'] = 12

# 直接读取各stage的文件
# Stage 1
y_pred_stage1 = np.load(r"E:\科研\心肾综合征\main_project\predict_result_stage/test_y_pred_proba_6_aki_48h_0.928349494934082_1.npy")
y_true_stage1 = np.load(r"E:\科研\心肾综合征\main_project\predict_result_stage/test_y_true_6_aki_48h_0.928349494934082_1.npy")

# Stage 2
y_pred_stage2 = np.load(r"E:\科研\心肾综合征\main_project\predict_result_stage/test_y_pred_proba_6_aki_48h_0.935296893119812_2.npy")
y_true_stage2 = np.load(r"E:\科研\心肾综合征\main_project\predict_result_stage/test_y_true_6_aki_48h_0.935296893119812_2.npy")

# Stage 3
y_pred_stage3 = np.load(r"E:\科研\心肾综合征\main_project\predict_result_stage/test_y_pred_proba_6_aki_48h_0.9608756303787231_3.npy")
y_true_stage3 = np.load(r"E:\科研\心肾综合征\main_project\predict_result_stage/test_y_true_6_aki_48h_0.9608756303787231_3.npy")

# 计算各stage的ROC曲线
fpr1, tpr1, _ = roc_curve(y_true_stage1, y_pred_stage1)
roc_auc1 = auc(fpr1, tpr1)

fpr2, tpr2, _ = roc_curve(y_true_stage2, y_pred_stage2)
roc_auc2 = auc(fpr2, tpr2)

fpr3, tpr3, _ = roc_curve(y_true_stage3, y_pred_stage3)
roc_auc3 = auc(fpr3, tpr3)


# 计算95%置信区间
def bootstrap_auc(y_true, y_pred, n_bootstraps=1000):
    auc_values = []
    rng = np.random.RandomState(42)

    for i in range(n_bootstraps):
        # 重采样
        indices = rng.randint(0, len(y_true), len(y_true))
        if len(np.unique(y_true[indices])) < 2:
            # 如果重采样的样本中只有一个类别，跳过
            continue

        fpr, tpr, _ = roc_curve(y_true[indices], y_pred[indices])
        auc_values.append(auc(fpr, tpr))

    # 计算95%置信区间
    auc_values = np.array(auc_values)
    ci_lower = np.percentile(auc_values, 2.5)
    ci_upper = np.percentile(auc_values, 97.5)
    return ci_lower, ci_upper


# 计算每个stage的95%置信区间
ci_lower1, ci_upper1 = bootstrap_auc(y_true_stage1, y_pred_stage1)
ci_lower2, ci_upper2 = bootstrap_auc(y_true_stage2, y_pred_stage2)
ci_lower3, ci_upper3 = bootstrap_auc(y_true_stage3, y_pred_stage3)

# 绘制ROC曲线
plt.figure(figsize=(10, 8))

# Stage 1曲线
plt.plot(fpr1, tpr1, color='blue', lw=2,
         label=f'Stage 1: AUC = {roc_auc1:.3f} (95% CI: {ci_lower1:.3f}-{ci_upper1:.3f})')

# Stage 2曲线
plt.plot(fpr2, tpr2, color='green', lw=2,
         label=f'Stage 2: AUC = {roc_auc2:.3f} (95% CI: {ci_lower2:.3f}-{ci_upper2:.3f})')

# Stage 3曲线
plt.plot(fpr3, tpr3, color='red', lw=2,
         label=f'Stage 3: AUC = {roc_auc3:.3f} (95% CI: {ci_lower3:.3f}-{ci_upper3:.3f})')

# 绘制对角线
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')

# 设置图形属性
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate', fontname='Times New Roman', fontsize=20)
plt.ylabel('True Positive Rate', fontname='Times New Roman', fontsize=20)
# plt.title('Receiver Operating Characteristic by AKI Stage',
#           fontname='Times New Roman', fontsize=14, fontweight='bold')

# 设置图例
legend = plt.legend(loc="lower right", prop={'family': 'Times New Roman', 'size': 16})
plt.grid(True, linestyle='--', alpha=0.7)

# 保存图形为高分辨率图片
plt.savefig('ROC_Curves_with_CI.png', dpi=300, bbox_inches='tight')

plt.show()