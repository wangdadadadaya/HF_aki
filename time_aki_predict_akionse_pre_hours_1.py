import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Masking, Dropout,BatchNormalization,GlobalMaxPooling1D,Conv1D,Multiply,Flatten,Reshape,MultiHeadAttention,Lambda
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping,ReduceLROnPlateau
import matplotlib.pyplot as plt
from keras.regularizers import l2
from tensorflow.keras import losses
from tensorflow.keras.regularizers import l1_l2
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import (LSTM, Bidirectional, Dropout, BatchNormalization,
                                     Dense, GlobalMaxPooling1D, GlobalAveragePooling1D,
                                     Concatenate, Input, Attention)
import tensorflow as tf
from tensorflow.keras.metrics import Metric,AUC, Accuracy
from tensorflow.keras import backend as K
import tensorflow.keras as keras
from keras import layers
from keras.layers import concatenate
from imblearn.over_sampling import SMOTE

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



def time_series_augment(X, noise_factor=0.01, shift_range=2):
    """
    时间序列增强：添加高斯噪声+随机平移
    X shape: (样本数, 时间步, 特征数)
    """
    X_aug = []
    for sample in X:
        # 1. 添加高斯噪声（模拟传感器噪声等）
        noise = np.random.normal(loc=0, scale=noise_factor, size=sample.shape)
        sample_noise = sample + noise

        # 2. 随机平移（保持时间趋势，改变起始点）
        shift = np.random.randint(-shift_range, shift_range + 1)
        if shift > 0:
            sample_shift = np.concatenate([np.zeros((shift, sample.shape[1])), sample_noise[:-shift]], axis=0)
        elif shift < 0:
            sample_shift = np.concatenate([sample_noise[-shift:], np.zeros((-shift, sample.shape[1]))], axis=0)
        else:
            sample_shift = sample_noise

        X_aug.append(sample_shift)
    return np.array(X_aug)

# --------------------------
# 1. 生成time_step_input数据
# --------------------------
def generate_time_step_sequences(num_samples, hour_get_data):
    """
    为num_samples个样本生成时间步序列
    每个样本的time_step_input为[1,2,...,hour_get_data]，形状为(hour_get_data, 1)
    """
    # 生成基础序列：[1, 2, ..., hour_get_data]
    base_sequence = np.arange(1, hour_get_data + 1)  # 从1开始，到hour_get_data结束
    # 扩展为(num_samples, hour_get_data, 1)形状（每个样本共享相同的时间步规律）
    time_step_sequences = np.tile(base_sequence, (num_samples, 1))  # 形状：(num_samples, hour_get_data)
    time_step_sequences = np.expand_dims(time_step_sequences, axis=-1)  # 形状：(num_samples, hour_get_data, 1)
    return time_step_sequences

def process_data_wlp(path_data,save_npz_path,hour_get_data,max_timesteps = 24):
    import pandas as pd
    import numpy as np
    from datetime import datetime

    # 读取Excel文件
    df = pd.read_excel(path_data)
    df['gender'] = df['gender'].map({'F': 0, 'M': 1})
    # 数据预处理
    # 将时间字符串转换为datetime对象
    df['prediction_time'] = pd.to_datetime(df['prediction_time'])
    df['aki_onset'] = pd.to_datetime(df['aki_onset'])
    df['icu_intime'] = pd.to_datetime(df['icu_intime'])
    mask = (df['aki_onset'] - df['icu_intime'] >= pd.Timedelta(hours=hour_get_data)) | (df['aki_onset'].isna())
    # 应用筛选
    df = df[mask]

    # 按hadm_id分组并按时间排序
    df.sort_values(by=['hadm_id', 'prediction_time'], inplace=True)

    # 初始化存储列表
    X_list = []  # 存储特征序列
    y_list = []  # 存储标签序列

    # 获取特征列索引（第6列到倒数第9列）
    start_col_idx = 6
    end_col_idx = -9  # aki_stage列之前的所有特征
    feature_columns = df.columns[start_col_idx:end_col_idx]

    # 最大序列长度


    # 遍历每个hadm_id
    for hadm_id, group in df.groupby('hadm_id'):
        print(hadm_id,'----------')
        # 提取特征
        num_get = int(hour_get_data)
        features = group[feature_columns].values[:num_get]

        # 确定当前序列的实际长度
        actual_length = len(features)

        # 创建全零填充序列
        padded_features = np.zeros((max_timesteps, len(feature_columns)))

        # 将实际数据放在序列末尾
        start_idx = max_timesteps - actual_length
        if start_idx < 0:
            # 如果超过24个时间步，取最后24个
            padded_features = features[-max_timesteps:]
        else:
            # 用序列的第一个特征向量填充前端
            padded_features[:] = features[0]  # 用第一个特征向量填充整个矩阵

            # 将实际数据放在序列末尾
            start_idx = max_timesteps - actual_length
            padded_features[start_idx:] = features
        # 检查aki_stage是否大于0
        label = 1 if (group['aki_stage'] > 0).any() else 0

        # 添加到列表
        X_list.append(padded_features)
        y_list.append(label)

    # 转换为NumPy数组
    X = np.array(X_list)  # 形状为 (样本数, 24, 特征数)
    y = np.array(y_list)  # 形状为 (样本数, 24)
    np.savez_compressed(
        save_npz_path,
        sequences=X,
        labels=y)

    # 打印结果验证
    print(f"X shape: {X.shape}")
    print(f"y shape: {y.shape}")
    print(f"示例标签分布: {np.unique(y, return_counts=True)}")
    return X,y

# 关键：必须使用Focal Loss替代交叉熵，解决灵敏度为0的核心问题

def create_temporal_features(features):
    """
    输入: 原始时序特征 (batch, hour_get_data, n_features)
    输出: 增强后的时序特征 (batch, hour_get_data, n_features + 4)
    """
    # 1. 特征变化率（斜率）：反映指标上升/下降趋势（如肌酐升高速度）
    diffs = tf.keras.layers.Lambda(lambda x: x[:, 1:, :] - x[:, :-1, :])(features)
    diffs = tf.pad(diffs, [[0, 0], [1, 0], [0, 0]], mode='constant')  # 补全首行

    # 2. 滑动窗口统计（最近6小时）：捕捉短期波动
    window = tf.keras.layers.GlobalAveragePooling1D(keepdims=True)
    rolling_mean = tf.keras.layers.Lambda(
        lambda x: tf.concat([window(x[:, max(0, i - 6):i + 1, :]) for i in range(x.shape[1])], axis=1)
    )(features)

    # 3. 缺失值占比：AKI前常出现数据缺失（临床意义显著）
    na_ratio = tf.keras.layers.Lambda(
        lambda x: tf.reduce_mean(tf.cast(tf.math.is_nan(x), tf.float32), axis=2, keepdims=True)
    )(features)
    features = tf.where(tf.math.is_nan(features), tf.zeros_like(features), features)  # 填充缺失值

    # 融合原始特征与衍生特征
    return tf.concat([features, diffs, rolling_mean, na_ratio], axis=-1)

def focal_loss(y_true, y_pred):
    y_true = tf.cast(y_true, tf.float32)
    pos_ratio = tf.maximum(tf.reduce_mean(y_true), 0.01)

    # 动态调整策略（核心修改）
    alpha = tf.minimum(0.5 / pos_ratio, 0.8)  # 上限控制防止过度偏向
    gamma = tf.where(
        tf.less(pos_ratio, 0.15),
        2.5,  # 中等不平衡时适度聚焦
        1.0   # 接近平衡时弱聚焦
    )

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
        metrics=[ 'AUC',
                 Sensitivity(threshold=0.5),
                 Specificity(threshold=0.5),
                 PPV(threshold=0.5),
                 NPV(threshold=0.5),
                  'accuracy'
                 ]
    )
    return model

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


# 主函数
def main():
    # # 加载数据
    # df = pd.read_csv('timeseries.csv')
    # print('df get done')
    # 处理数据
    hour_get_data = 72
    max_timesteps =72
    npz_path = 'train_{0}.npz'.format(hour_get_data)
    X, y = process_data_wlp('特征3.xlsx',npz_path,hour_get_data,max_timesteps)
    # data = np.load('series.npz')
    # X = np.load(npz_path)['sequences']
    # y = np.load(npz_path)['labels']
    X = np.nan_to_num(X, nan=0.0)
    # 划分数据集
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y,shuffle=True
    )
    # 打印结果验证
    print(f"所有标签分布: {np.mean(y)}")
    print(f"训练集标签分布: {np.mean(y_train)}")
    print(f"测试集标签分布: {np.mean(y_test)}")
    print(f"测试集数量: {len(y_test)}")

    # 将数据 reshape 为 (样本数 * 时间步, 特征数) 以计算每个特征的均值/方差
    X_train_reshaped = X_train.reshape(-1, X_train.shape[-1])  # (15*24, 61) = (360, 61)

    # 计算均值和标准差
    scaler = StandardScaler()
    scaler.fit(X_train_reshaped)  # 只拟合训练数据
    # 对训练数据归一化
    X_train_norm = scaler.transform(X_train_reshaped).reshape(X_train.shape)  # (15, 24, 61)
    #增加噪声
    X_train_aug = time_series_augment(X_train_norm)
    # 如果是测试数据，用同样的 scaler 转换
    X_test_norm = scaler.transform(X_test.reshape(-1, X_test.shape[-1])).reshape(X_test.shape)

    time_step_train = generate_time_step_sequences(len(X_train),hour_get_data)
    time_step_test = generate_time_step_sequences(len(X_test),hour_get_data)


    # 构建模型
    model = build_model((X.shape[1], X.shape[2]))

    # 训练模型
    # early_stopping = EarlyStopping(monitor='val_auc', mode='max',patience=50, min_delta=0.001,restore_best_weights=True)
    early_stopping = EarlyStoppingOnAUC(monitor='val_auc', target=0.80, verbose=1)  # 自定义早停

    # 学习率调度：AUC停滞时降低学习率，精细优化
    lr_scheduler = ReduceLROnPlateau(
        monitor='val_auc',  # 监控验证集AUC（越大越好）
        mode='max',
        factor=0.7,  # 衰减系数：新学习率 = 当前学习率 * 0.5
        patience=5,  # 3轮指标无改善则衰减
        min_lr=1e-6,  # 最小学习率（避免衰减到0）
        verbose=1  # 打印学习率变化信息
    )

    history = model.fit(
        X_train_aug,
        y_train,
        validation_split=0.2,
        # validation_data=({'time_input': X_test_norm, 'time_step_input': time_step_test},y_test),
        epochs=100,
        batch_size=24,
        # class_weight = {0:1,1:5},
        callbacks=[early_stopping,lr_scheduler],
        verbose=1
    )

    # 评估模型
    test_loss, test_auc,test_Sensitivity,test_Specificity,test_ppv,test_npv,test_acc = model.evaluate(X_test_norm, y_test)
    print(f"\nTest Accuracy: {test_acc:.4f}, Test AUC: {test_auc:.4f}, test_Sensitivity: {test_Sensitivity:.4f}, test_Specificity: {test_Specificity:.4f},test_ppv: {test_npv:.4f},test_ppv: {test_npv:.4f}")

    #保存预测概率，方便画测试集的ROC曲线
    # 注意：用predict方法获取原始概率（sigmoid输出），而不是分类标签
    y_pred_proba = model.predict(X_test_norm)
    # 3. 保存预测概率（用于绘制ROC曲线）
    # 方法1：用numpy保存为.npy文件（推荐，占用空间小）
    np.save('test_y_pred_proba_{0}_{1}.npy'.format(hour_get_data,test_auc), y_pred_proba)
    np.save('test_y_true_{0}_{1}.npy'.format(hour_get_data,test_auc), y_test)  # 同时保存真实标签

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
    plt.title('AUC Evolation')
    plt.legend()
    plt.tight_layout()
    plt.savefig('training_history.png')

    # 保存模型
    model.save('aki_prediction_model.h5')
    print("Model saved successfully.")


if __name__ == "__main__":
    main()