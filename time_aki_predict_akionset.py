import pandas as pd
import numpy as np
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

def process_data_wlp(path_data,save_npz_path,hour_get_data,max_timesteps = 24):
    import pandas as pd
    import numpy as np
    from datetime import datetime

    # 读取Excel文件
    df = pd.read_excel(path_data)

    # 数据预处理
    # 将时间字符串转换为datetime对象
    df['gender'] = df['gender'].map({'F': 0, 'M': 1})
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
    end_col_idx = -8  # aki_stage列之前的所有特征
    feature_columns = df.columns[start_col_idx:end_col_idx]



    # 遍历每个hadm_id
    for hadm_id, group in df.groupby('hadm_id'):
        print(hadm_id,'----------')
        # 提取特征
        features = group[feature_columns].values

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
    hour_get_data = 12
    max_timesteps = 24
    target_name = 'discharge'
    npz_path = 'train_{0}.npz'.format(hour_get_data)
    X, y = process_data_wlp('特征3_1.xlsx',npz_path,hour_get_data,max_timesteps)
    # X = np.load(npz_path)['sequences']
    # y = np.load(npz_path)['labels']
    X = np.nan_to_num(X, nan=0.0)
    # 划分数据集
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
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
    early_stopping = EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True)
    # early_stopping = EarlyStoppingOnAUC(monitor='val_auc', target=0.82, verbose=1)  # 自定义早停

    history = model.fit(
        X_train_norm, y_train,
        # validation_split=0.2,
        validation_data=(X_test_norm ,y_test),
        epochs=600,
        batch_size=32,
        class_weight = {0:1,1:3},
        callbacks=[early_stopping],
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
    np.save(r'E:\科研\心肾综合征\main_project\predicu_result_discharge/test_y_pred_proba_{0}_{1}_{2}.npy'.format(hour_get_data,target_name,test_auc), y_pred_proba)
    np.save(r'E:\科研\心肾综合征\main_project\predicu_result_discharge/test_y_true_{0}_{1}_{2}.npy'.format(hour_get_data,target_name,test_auc), y_test)  # 同时保存真实标签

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


if __name__ == "__main__":
    main()