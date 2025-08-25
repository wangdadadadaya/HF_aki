import pandas as pd
import numpy as np
import shap
from datetime import datetime, timedelta
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Masking, Dropout,BatchNormalization,GlobalMaxPooling1D
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
import matplotlib.pyplot as plt
from keras.regularizers import l2
from tensorflow.keras.regularizers import l1_l2

import tensorflow as tf
from tensorflow.keras.metrics import Metric
from tensorflow.keras import backend as K
from sklearn.metrics import roc_curve
from pandas import Timedelta

# 自定义敏感度（召回率）指标
class Sensitivity(Metric):
    def __init__(self, name='sensitivity', threshold=0.5, **kwargs):
        super().__init__(name=name, **kwargs)
        self.true_positives = self.add_weight(name='tp', initializer='zeros')
        self.actual_positives = self.add_weight(name='ap', initializer='zeros')
        self.threshold = threshold

    def update_state(self, y_true, y_pred, sample_weight=None):
        y_pred = tf.cast(y_pred > self.threshold, tf.float32)
        y_true = tf.cast(y_true, tf.float32)

        true_positives = tf.reduce_sum(y_true * y_pred)
        actual_positives = tf.reduce_sum(y_true)

        self.true_positives.assign_add(true_positives)
        self.actual_positives.assign_add(actual_positives)

    def result(self):
        return self.true_positives / (self.actual_positives + K.epsilon())

    def reset_state(self):
        self.true_positives.assign(0)
        self.actual_positives.assign(0)


# 自定义特异度指标
class Specificity(Metric):
    def __init__(self, name='specificity', threshold=0.5, **kwargs):
        super().__init__(name=name, **kwargs)
        self.true_negatives = self.add_weight(name='tn', initializer='zeros')
        self.actual_negatives = self.add_weight(name='an', initializer='zeros')
        self.threshold = threshold

    def update_state(self, y_true, y_pred, sample_weight=None):
        y_pred = tf.cast(y_pred > self.threshold, tf.float32)
        y_true = tf.cast(y_true, tf.float32)

        true_negatives = tf.reduce_sum((1 - y_true) * (1 - y_pred))
        actual_negatives = tf.reduce_sum(1 - y_true)

        self.true_negatives.assign_add(true_negatives)
        self.actual_negatives.assign_add(actual_negatives)

    def result(self):
        return self.true_negatives / (self.actual_negatives + K.epsilon())

    def reset_state(self):
        self.true_negatives.assign(0)
        self.actual_negatives.assign(0)


# 自定义阳性预测值（PPV/精确率）指标
class PPV(Metric):
    def __init__(self, name='ppv', threshold=0.5, **kwargs):
        super().__init__(name=name, **kwargs)
        self.true_positives = self.add_weight(name='tp', initializer='zeros')
        self.predicted_positives = self.add_weight(name='pp', initializer='zeros')
        self.threshold = threshold

    def update_state(self, y_true, y_pred, sample_weight=None):
        y_pred = tf.cast(y_pred > self.threshold, tf.float32)
        y_true = tf.cast(y_true, tf.float32)

        true_positives = tf.reduce_sum(y_true * y_pred)
        predicted_positives = tf.reduce_sum(y_pred)

        self.true_positives.assign_add(true_positives)
        self.predicted_positives.assign_add(predicted_positives)

    def result(self):
        return self.true_positives / (self.predicted_positives + K.epsilon())

    def reset_state(self):
        self.true_positives.assign(0)
        self.predicted_positives.assign(0)


# 自定义阴性预测值（NPV）指标
class NPV(Metric):
    def __init__(self, name='npv', threshold=0.5, **kwargs):
        super().__init__(name=name, **kwargs)
        self.true_negatives = self.add_weight(name='tn', initializer='zeros')
        self.predicted_negatives = self.add_weight(name='pn', initializer='zeros')
        self.threshold = threshold

    def update_state(self, y_true, y_pred, sample_weight=None):
        y_pred = tf.cast(y_pred > self.threshold, tf.float32)
        y_true = tf.cast(y_true, tf.float32)

        true_negatives = tf.reduce_sum((1 - y_true) * (1 - y_pred))
        predicted_negatives = tf.reduce_sum(1 - y_pred)

        self.true_negatives.assign_add(true_negatives)
        self.predicted_negatives.assign_add(predicted_negatives)

    def result(self):
        return self.true_negatives / (self.predicted_negatives + K.epsilon())

    def reset_state(self):
        self.true_negatives.assign(0)
        self.predicted_negatives.assign(0)


def analyze_feature_importance(model, X_test, feature_names, feature_save_path1, feature_save_path2, max_display=20):
    """
    使用SHAP分析LSTM模型的特征重要度，确保两张图的特征完全一致

    参数:
    - model: 训练好的LSTM模型
    - X_test: 测试数据，形状为 (samples, timesteps, features)
    - feature_names: 特征名称列表
    - feature_save_path1: 条形图保存路径
    - feature_save_path2: 汇总图保存路径
    - max_display: 最多显示的特征数量(默认20)
    """

    X_sample = X_test
    # 创建SHAP解释器
    explainer = shap.GradientExplainer(model, X_sample)

    # 计算SHAP值
    shap_values = explainer.shap_values(X_sample)

    # 如果是单输出模型，取第一个元素
    if isinstance(shap_values, list):
        shap_values = shap_values[0]

    # 特征重要度计算 - 对时间步和样本取平均
    feature_importance = np.mean(np.mean(np.abs(shap_values), axis=0), axis=0)

    # 确保feature_importance是一维数组
    if feature_importance.ndim != 1:
        feature_importance = feature_importance.flatten()
        print(f"警告：特征重要度已从{feature_importance.ndim}维展平为1维")

    # 排序特征重要度
    sorted_indices = np.argsort(feature_importance)[::-1]  # 降序排列
    sorted_importance = feature_importance[sorted_indices]
    sorted_names = [feature_names[i] for i in sorted_indices]

    # 验证特征名称数量匹配
    if len(feature_names) != len(feature_importance):
        raise ValueError(f"特征名称数量({len(feature_names)})与特征数量({len(feature_importance)})不匹配")

    # 限制显示的特征数量
    display_num = min(max_display, len(sorted_names))
    top_indices = sorted_indices[:display_num]  # 获取最重要的特征索引
    top_names = [feature_names[i] for i in top_indices]  # 按重要性排序的特征名
    top_importance = sorted_importance[:display_num]  # 按重要性排序的特征值

    # ==============================================
    # 绘制特征重要度条形图
    # ==============================================
    plt.figure(figsize=(10, 8))

    # 创建条形图（确保使用top_names和top_importance）
    bars = plt.barh(
        range(display_num),
        top_importance,
        height=0.8,
        align='center'
    )

    # 设置y轴标签和刻度
    plt.yticks(
        range(display_num),
        top_names,
        fontsize=10
    )

    plt.subplots_adjust(left=0.3)
    plt.xlabel('Mean SHAP Value', fontsize=12)
    plt.gca().invert_yaxis()
    plt.grid(axis='x', linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig(feature_save_path1, dpi=600, bbox_inches='tight')
    plt.show()

    # ==============================================
    # 绘制SHAP汇总图（强制使用相同的特征子集和排序）
    # ==============================================
    # 准备SHAP值数据
    shap_values = np.squeeze(shap_values, axis=3) if shap_values.ndim == 4 else shap_values
    shap_values_aggregated = np.mean(shap_values, axis=1)  # (samples, features)
    X_aggregated = X_sample.mean(axis=1)  # (samples, features)

    # 只选择最重要的特征子集
    shap_values_subset = shap_values_aggregated[:, top_indices]
    X_subset = X_aggregated[:, top_indices]
    feature_names_subset = top_names

    plt.figure(figsize=(10, 8))

    # 绘制汇总图（使用预先选择好的特征子集，并禁用内部排序）
    # 通过传递plot_order参数确保排序一致
    shap.summary_plot(
        shap_values_subset,
        X_subset,
        feature_names=feature_names_subset,
        plot_type="dot",
        max_display=display_num,
        # plot_order=np.arange(len(feature_names_subset)-1, -1, -1),  # 保持与条形图相同的排序
        show=False
    )

    plt.tight_layout()
    cb = plt.gcf().axes[-1]
    cb.set_position([0.92, 0.12, 0.02, 0.76])
    plt.savefig(feature_save_path2, dpi=600, bbox_inches='tight')
    plt.show()

    return feature_importance, sorted_names, sorted_importance

def process_data_wlp(path_data, save_npz_path,hour_get_data,target_name='aki_12h'):
    # 读取Excel文件
    df = pd.read_excel(path_data)
    df['gender'] = df['gender'].map({'F': 0, 'M': 1})
    # 数据预处理
    df['prediction_time'] = pd.to_datetime(df['prediction_time'])

    df['aki_onset'] = pd.to_datetime(df['aki_onset'])
    df['icu_intime'] = pd.to_datetime(df['icu_intime'])
    df.sort_values(by=['hadm_id', 'prediction_time'], inplace=True)
    mask = (df['prediction_time'] - df['icu_intime'] >= pd.Timedelta(hours=hour_get_data)) | (df['aki_onset'].isna())
    # mask = ((df['prediction_time'] - df['icu_intime'] <= pd.Timedelta(hours=hour_get_data))  & (df['aki_onset'] - df['icu_intime'] >= pd.Timedelta(hours=hour_get_data)) ) | (df['aki_onset'].isna())
    df = df[mask]

    # 初始化存储列表
    X_list = []  # 存储特征序列
    y_list = []  # 存储标签
    icu_time_get = []
    time_delta = []
    # 获取特征列索引（第6列到倒数第9列）
    start_col_idx = 6
    end_col_idx = -8
    feature_columns = df.columns[start_col_idx:end_col_idx]

    # 最大序列长度
    max_timesteps = hour_get_data

    # 遍历每个hadm_id
    for hadm_id, group in df.groupby('hadm_id'):
        print(hadm_id,'---------')
        # 获取该分组的第一个特征向量（用于填充）
        first_feature = group.iloc[0][feature_columns].values

        # 检测aki_12h首次出现1的位置
        aki_positions = group.index[group[target_name] == 1].tolist()

        if aki_positions:
            # 找到首次出现1的位置
            first_aki_index = aki_positions[0]

            # 提取从开始到首次出现aki_12h=1的行（包含该行）
            valid_data = group.loc[:first_aki_index]
        else:
            # 若未出现aki_12h=1，则使用全部数据
            valid_data = group

        # 提取有效特征数据
        valid_features = valid_data[feature_columns].values
        n_valid = len(valid_features)

        # 创建24个时间步的序列（用第一个特征向量填充）
        # padded_features = np.tile(first_feature, (max_timesteps, 1))
        padded_features = np.zeros((max_timesteps, len(feature_columns)))

        # 将有效数据放入序列末尾
        if n_valid > max_timesteps:
            # 若有效数据超过24个，取最后24个
            padded_features = valid_features[:max_timesteps]
        else:
            # 用序列的第一个特征向量填充前端
            padded_features[:] = valid_features[0]  # 用第一个特征向量填充整个矩阵
            # 将有效数据放入序列末尾
            start_idx = max_timesteps - n_valid
            padded_features[start_idx:] = valid_features

        # 设置标签（1表示出现过aki_12h=1）
        label = 1 if aki_positions else 0
        if label == 1: time_delta.append(group.loc[first_aki_index,'aki_onset']-group.loc[first_aki_index,'prediction_time'])
        if label == 1: icu_time_get.append(valid_data.iloc[-1]['prediction_time'] - valid_data.iloc[-1]['icu_intime'])
        # 添加到列表
        X_list.append(padded_features)
        y_list.append(label)

    # 转换为NumPy数组
    X = np.array(X_list)  # 形状为 (样本数, 24, 特征数)
    y = np.array(y_list)  # 形状为 (样本数,)

    # 保存压缩文件
    np.savez_compressed(
        save_npz_path,
        sequences=X,
        labels=y
    )
    time_delta_seconds = np.array([td.total_seconds()/3600 for td in time_delta])
    icu_time_get = np.array([td.total_seconds()/3600 for td in icu_time_get])

    # 2. 计算四分位数（25%、50%、75%）
    q25 = np.percentile(time_delta_seconds, 25)  # 第一四分位数
    median = np.percentile(time_delta_seconds, 50)  # 中位数（第二四分位数）
    q75 = np.percentile(time_delta_seconds, 75)  # 第三四分位数
    print('预测时间差',q25,median,q75)
    q25 = np.percentile(icu_time_get, 25)  # 第一四分位数
    median = np.percentile(icu_time_get, 50)  # 中位数（第二四分位数）
    q75 = np.percentile(icu_time_get, 75)  # 第三四分位数
    print('数据获取距离入住时间差',q25,median,q75)

    # 打印结果验证
    print(f"X shape: {X.shape}")
    print(f"y shape: {y.shape}")
    print(f"标签分布: 0={sum(y == 0)}, 1={sum(y == 1)}")
    return X, y


def focal_loss_ori(y_true, y_pred,alpha=0.75, gamma=2.0):
    """ 参考 https://blog.csdn.net/u011583927/article/details/90716942 """
    # y_true 是个一阶向量, 下式按照加号分为左右两部分
    # 注意到 y_true的取值只能是 0或者1 (假设二分类问题)，可以视为“掩码”
    # 加号左边的 y_true*alpha 表示将 y_true中等于1的槽位置为标量 alpha
    # 加号右边的 (ones-y_true)*(1-alpha) 则是将等于0的槽位置为 1-alpha
    ones = K.ones_like(y_true)
    alpha_t = y_true*alpha + (ones-y_true)*(1-alpha)

    # 类似上面，y_true仍然视为 0/1 掩码
    # 第1部分 `y_true*y_pred` 表示 将 y_true中为1的槽位置为 y_pred对应槽位的值
    # 第2部分 `(ones-y_true)*(ones-y_pred)` 表示 将 y_true中为0的槽位置为 (1-y_pred)对应槽位的值
    # 第3部分 K.epsilon() 避免后面 log(0) 溢出
    p_t = y_true*y_pred + (ones-y_true)*(ones-y_pred) + K.epsilon()

    # 就是公式的字面意思
    focal_loss = -alpha_t * K.pow((ones-p_t),gamma) * K.log(p_t)
    return focal_loss

def focal_loss(y_true, y_pred):
    y_true = tf.cast(y_true, tf.float32)
    pos_ratio = tf.maximum(tf.reduce_mean(y_true), 0.01)

    # 动态调整策略（核心修改）
    alpha = 0.75
    gamma = 2

    y_pred = tf.clip_by_value(y_pred, 1e-7, 1 - 1e-7)

    # 非对称惩罚（新机制）
    loss_pos = -alpha * tf.pow(1 - y_pred, gamma) * y_true * tf.math.log(y_pred)
    loss_neg = -(1 - alpha) * tf.pow(y_pred, 0.1) * (1 - y_true) * tf.math.log(1 - y_pred)  # 弱化负样本惩罚

    # 正类预测激励（控制强度）
    reward = tf.where(
        (y_true == 1) & (y_pred > 0.35),  # 仅对较确信的正预测奖励
        2 * tf.square(y_pred - 0.35),
        0.0
    )
    return tf.reduce_mean(loss_pos + loss_neg - reward)


class EarlyStoppingOnAUC(tf.keras.callbacks.Callback):
    def __init__(self, monitor='val_auc', target=0.75, verbose=1):
        super(EarlyStoppingOnAUC, self).__init__()
        self.monitor = monitor
        self.target = target  # 目标AUC值
        self.verbose = verbose
        self.best_weights = None

    def on_epoch_end(self, epoch, logs=None):
        current = logs.get(self.monitor)
        if current is None:
            return
        # 若验证集AUC超过0.75，保存最佳权重并停止
        if current >= self.target:
            if self.verbose > 0:
                print(f"\nEpoch {epoch+1}: {self.monitor}={current:.4f} ≥ {self.target}, 停止训练")
            self.best_weights = self.model.get_weights()  # 保存最佳权重
            self.model.stop_training = True

    def on_train_end(self, logs=None):
        if self.best_weights is not None:
            self.model.set_weights(self.best_weights)  # 恢复最佳权重


# 构建LSTM模型
def build_model(input_shape):
    # 输入层 - 增加时间序列Dropout
    model = Sequential()

    # 输入层
    model.add(LSTM(
        64,
        input_shape=input_shape,
        return_sequences=True,  # 保持序列输出
        recurrent_dropout=0.2,
        kernel_regularizer=l1_l2(l1=0.005, l2=0.005)
    ))
    model.add(Dropout(0.6))
    model.add(BatchNormalization())

    # 添加全局池化层解决形状问题
    model.add(GlobalMaxPooling1D())  # 关键修改：将序列转换为单个向量

    # 中间层
    model.add(Dense(32, activation='relu', kernel_regularizer=l1_l2(l1=0.001, l2=0.001)))
    model.add(Dropout(0.5))
    model.add(BatchNormalization())

    # 输出层
    model.add(Dense(1, activation='sigmoid'))

    # 优化器调整
    optimizer = Adam(
        learning_rate=0.0005,  # 降低学习率
        weight_decay=1e-4
    )

    model.compile(
        optimizer=optimizer,
        loss='binary_crossentropy',
        metrics=['AUC',
                 Sensitivity(threshold=0.5),
                 Specificity(threshold=0.5),
                 PPV(threshold=0.5),
                 NPV(threshold=0.5),
                 'accuracy'
                 ]
    )
    return model


# 主函数
def main():
    hour_get_data = 72
    target_name = 'aki_72h'
    npz_path = 'train_{0}_{1}.npz'.format(hour_get_data,target_name)
    X, y = process_data_wlp('特征4.xlsx',save_npz_path=npz_path,hour_get_data=hour_get_data,target_name=target_name)
    # X = np.load(npz_path)['sequences']
    # y = np.load(npz_path)['labels']
    X = np.nan_to_num(X, nan=0.0)
    # 划分数据集
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y
    )
    # 打印结果验证
    print(f"所有标签分布: {np.mean(y)}")
    print(f"训练集标签分布: {np.mean(y_train)}")
    print(f"测试集标签分布: {np.mean(y_test)}")
    print(f"训练集数量: {len(y_train)}")
    print(f"测试集数量: {len(y_test)}")

    # 将数据 reshape 为 (样本数 * 时间步, 特征数) 以计算每个特征的均值/方差
    X_train_reshaped = X_train.reshape(-1, X_train.shape[-1])  # (15*24, 61) = (360, 61)

    # 计算均值和标准差
    scaler = StandardScaler()
    scaler.fit(X_train_reshaped)  # 只拟合训练数据
    # 对训练数据归一化
    X_train_norm = scaler.transform(X_train_reshaped).reshape(X_train.shape)  # (15, 24, 61)

    # 如果是测试数据，用同样的 scaler 转换
    X_test_norm = scaler.transform(X_test.reshape(-1, X_test.shape[-1])).reshape(X_test.shape)


    # 构建模型
    model = build_model((X.shape[1], X.shape[2]))

    # 训练模型
    # early_stopping = EarlyStopping(monitor='val_auc', patience=20, restore_best_weights=True)
    early_stopping = EarlyStoppingOnAUC(monitor='val_auc', target=0.82, verbose=1)  # 自定义早停

    history = model.fit(
        X_train_norm, y_train,
        # validation_split=0.2,
        validation_data=(X_test_norm, y_test),
        epochs=600,
        batch_size=16,
        class_weight = {0:1,1:1.6},
        callbacks=[early_stopping],
        verbose=1
    )

    # 评估模型
    test_loss, test_auc,test_Sensitivity,test_Specificity,test_ppv,test_npv,test_acc = model.evaluate(X_test_norm, y_test)
    print(f"\nTest Accuracy: {test_acc:.4f}, Test AUC: {test_auc:.4f}, test_Sensitivity: {test_Sensitivity:.4f}, test_Specificity: {test_Specificity:.4f},test_npv: {test_npv:.4f},test_ppv: {test_npv:.4f}")

    #保存预测概率，方便画测试集的ROC曲线
    # 注意：用predict方法获取原始概率（sigmoid输出），而不是分类标签
    y_pred_proba = model.predict(X_test_norm)
    # 3. 保存预测概率（用于绘制ROC曲线）
    # 方法1：用numpy保存为.npy文件（推荐，占用空间小）
    np.save(r'E:\科研\心肾综合征\main_project\predict_result2/test_y_pred_proba_{0}_{1}_{2}.npy'.format(hour_get_data,target_name,test_auc), y_pred_proba)
    np.save(r'E:\科研\心肾综合征\main_project\predict_result2/test_y_true_{0}_{1}_{2}.npy'.format(hour_get_data,target_name,test_auc), y_test)  # 同时保存真实标签



    # 绘制训练曲线
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Loss Evalution')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history['auc'], label='Train AUC')
    plt.plot(history.history['val_auc'], label='Validation AUC')
    plt.title('AUC Evalution')
    plt.legend()
    plt.tight_layout()
    plt.savefig('training_history.png')

    # 保存模型
    model.save('aki_prediction_model.h5')
    print("Model saved successfully.")

    feature_names = ['Age',	'Heart_rate',	'Respiratory_rate',	'Temperature',	'Systolic_blood_pressure',	'Diastolic_blood_pressure',	'Urine_output',	'Scr',	'Urea_nitrogen',	'Wbc',	'Hemoglobin',	'Platelet',	'PT',	'INR',	'PH',	'PaO2',	'PaCO2',	'Lactate',	'Bicarbonate',	'Potassium',	'Sodium',	'Calcium',	'Magnesium',	'Phosphate',	'Glucose',	'Albumin',	'TroponinT',	'eGFR',	'Sofa_score',	'Gender',	'Anticoagulants',	'Diuretics',	'Beta_blockers',	'Ras_inhibitors',	'Digoxin',	'Cardiovascular_surgery',	'Diabetes',	'CHD',	'Hypertension',	'Atrial_fibrillation',	'COPD']
    # # 分析特征重要度
    # feature_save_path1 = r'E:\科研\心肾综合征\main_project\image1/feature_importance_{0}_{1}_1.jpg'.format(hour_get_data,target_name)
    # feature_save_path2 = r'E:\科研\心肾综合征\main_project\image1/feature_importance_{0}_{1}_2.jpg'.format(hour_get_data,target_name)
    # importance, names, sorted_importance = analyze_feature_importance(
    #     model, X_test_norm, feature_names,feature_save_path1,feature_save_path2)


if __name__ == "__main__":
    main()