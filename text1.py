import numpy as np  # 数值计算库
import pandas as pd  # 数据处理库
import seaborn as sns  # 可视化库
import matplotlib.pyplot as plt  # 画图工具
from xgboost import XGBClassifier  # XGBoost分类器
from sklearn.svm import SVC  # 支持向量机分类器
from sklearn.model_selection import train_test_split
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler  # 标准化工具
from sklearn.ensemble import RandomForestClassifier  # 随机森林分类器
from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.metrics import precision_recall_fscore_support
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# 设置 Matplotlib 以支持中文显示
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
# 解决负号 '-' 显示问题
plt.rcParams['axes.unicode_minus'] = False

# 加载数据集
df = pd.read_csv('manufacturing_defect_dataset.csv')

# 查看数据的基本信息
print("数据基本信息")
print(df.info())  # 显示数据类型、缺失值情况等基本信息
print(" ")

# 检查缺失值
print("每列缺失值")
print(df.isnull().sum())  # 统计每列缺失值数量
print(" ")
# 处理缺失值
df.fillna(df.mean(), inplace=True)  # 用每列的均值填充缺失值

# 将特征和标签分开
X = df.drop('DefectStatus', axis=1)  # X 为所有特征（去除目标列）
y = df['DefectStatus']  # y 为目标变量（0=无缺陷，1=有缺陷）

# 数据标准化
scaler = StandardScaler()  # StandardScaler 将特征转换为均值为 0，标准差为 1 的正态分布
X_scaled = scaler.fit_transform(X)  # 标准化数据，使其均值为 0，标准差为 1

# 切分数据集为训练集和测试集（80%训练，20%测试），random_state=42 保证结果可复现。
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
print(f"训练集大小: {X_train.shape}, 测试集大小: {X_test.shape}\n")

# 支持向量机（SVM）模型训练与预测
# 创建SVM分类器。RBF：使用高斯核函数，适合非线性数据，把数据映射到高维，使其线性可分
# C=1.0：正则化参数，越大越趋向低偏差（高拟合），gamma='scale'：自动根据特征数量和方差设定核函数参数
svm_model = SVC(kernel='rbf', C=10, gamma='auto', random_state=42)
svm_model.fit(X_train, y_train)

# 进行预测
y_pred_svm = svm_model.predict(X_test)

# 输出分类报告与准确率
print("SVM 模型分类报告:")
print(classification_report(y_test, y_pred_svm, digits=3))

# 输出混淆矩阵
print("SVM 混淆矩阵:")
print(confusion_matrix(y_test, y_pred_svm))
# 准确率
svm_accuracy = accuracy_score(y_test, y_pred_svm)
print(f"SVM 模型准确率: {svm_accuracy:.4f}\n")

# 计算并可视化 SVM 混淆矩阵
cm_svm = confusion_matrix(y_test, y_pred_svm)
sns.heatmap(cm_svm, annot=True, fmt='d', cmap='Greens', xticklabels=['无缺陷', '有缺陷'],
            yticklabels=['无缺陷', '有缺陷'])
plt.xlabel('预测值')
plt.ylabel('实际值')
plt.title('SVM 混淆矩阵')
plt.yticks(rotation=0)  # 让纵坐标文字横着显示
print("绘制 SVM 混淆矩阵：")
plt.show()

# 使用GridSearchCV对模型调参
# 尝试多个组合，寻找最优参数。scale是新默认值（比老的 'auto' 更稳）
svm_param_grid = {
    'C': [0.1, 1, 10],
    'gamma': [1, 0.1, 0.01],
    'kernel': ['rbf']
}
# 网格搜索使用3折交叉验证，n_jobs=-1 控制是否并行计算。-1 表示使用电脑的所有 CPU 核心来加速搜索
svm_grid_search = GridSearchCV(SVC(), svm_param_grid, cv=3, n_jobs=-1)
svm_grid_search.fit(X_train, y_train)

# 最佳参数和模型
print(f"SVM 最佳参数: {svm_grid_search.best_params_}")
best_svm_model = svm_grid_search.best_estimator_

# 最佳模型预测与评估
y_pred_best_svm = best_svm_model.predict(X_test)
print("SVM 最佳模型分类报告:")
print(classification_report(y_test, y_pred_best_svm, digits=3))
print(" ")



# XGBoost 模型训练
# XGBoost 是一种基于 梯度提升 的 Boosting 集成学习方法，通过多棵弱树逐步提升性能，适合处理结构化数据，具有正则化功能。
# 创建 XGBoost 分类器，对于二分类问题，logloss 是非常标准且有效的衡量指标
xgb_model = XGBClassifier(eval_metric='logloss', random_state=42)
xgb_model.fit(X_train, y_train)

# 预测
y_pred_xgb = xgb_model.predict(X_test)

# 输出分类报告和混淆矩阵
print("XGBoost 分类报告:")
print(classification_report(y_test, y_pred_xgb, digits=3))

print("XGBoost 混淆矩阵:")
print(confusion_matrix(y_test, y_pred_xgb))  # 输出混淆矩阵
# 计算准确率
accuracy = accuracy_score(y_test, y_pred_xgb)
print(f"XGBoost 模型准确率: {accuracy:.4f}\n")  # 打印准确率

# 计算并可视化 XGBoost 混淆矩阵
cm_xgb = confusion_matrix(y_test, y_pred_xgb)
sns.heatmap(cm_xgb, annot=True, fmt='d', cmap='Purples', xticklabels=['无缺陷', '有缺陷'],
            yticklabels=['无缺陷', '有缺陷'])
plt.xlabel('预测值')
plt.ylabel('实际值')
plt.title('XGBoost 混淆矩阵')
plt.yticks(rotation=0)  # 让纵坐标文字横着显示
print("绘制 XGboost 混淆矩阵：")
plt.show()

# 使用 GridSearchCV 进行超参数调优
# n_estimators：树的数量，影响模型复杂度， max_depth：树的最大深度，控制模型拟合程度
# learning_rate：每次迭代步长，降低其值能防止过拟合，subsample：每轮使用部分样本防止过拟合。
xgb_param_grid = {
    'n_estimators': [50, 100, 150, 200],
    'max_depth': [3, 4, 5, 6,],
    'learning_rate': [0.01, 0.05, 0.1, 0.2],
    'subsample': [0.6, 0.8, 1.0]
}
# logloss（对数损失）关注模型预测的概率分布与实际标签之间的匹配程度，不仅是预测的准确性，还有模型的置信度
# 使用3折交叉验证，指定评价指标为准确率（accuracy），verbose=1：在每次参数组合被训练时，输出一行日志
xgb_grid_search = GridSearchCV(XGBClassifier(eval_metric='logloss', random_state=42),
                               param_grid=xgb_param_grid, cv=3, scoring='accuracy', n_jobs=-1, verbose=1)
xgb_grid_search.fit(X_train, y_train)

# 输出最佳参数和模型
print(f"XGBoost 最佳参数: {xgb_grid_search.best_params_}")
best_xgb_model = xgb_grid_search.best_estimator_

# 最佳模型预测与评估
y_pred_best_xgb = best_xgb_model.predict(X_test)
print("XGBoost 最佳模型分类报告:")
print(classification_report(y_test, y_pred_best_xgb, digits=3))
print(" ")



# 随机森林模型训练
# 随机森林是一种 Bagging 集成学习算法，通过多棵决策树投票结果提升准确率、稳定性，能够处理高维和缺失数据，抗过拟合。
# 使用训练集训练 随机森林分类器，并进行预测。创建随机森林分类器，使用 100 棵决策树
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
# 训练模型
rf_model.fit(X_train, y_train)
# 在测试集上预测
y_pred_rf = rf_model.predict(X_test)

# 输出分类报告
print("随机森林 分类报告:")
print(print(classification_report(y_test, y_pred_rf, digits=3)))

# 输出混淆矩阵
print("随机森林 混淆矩阵:")
print(confusion_matrix(y_test, y_pred_rf))
# 准确率
accuracy = accuracy_score(y_test, y_pred_rf)
print(f"随机森林 模型准确率: {accuracy:.4f}\n")

# 计算并可视化 混淆矩阵
cm_rf = confusion_matrix(y_test, y_pred_rf)
sns.heatmap(cm_rf, annot=True, fmt='d', cmap='Blues', xticklabels=['无缺陷', '有缺陷'],
            yticklabels=['无缺陷', '有缺陷'])
plt.xlabel('预测值')
plt.ylabel('实际值')
plt.title('随机森林 混淆矩阵')
plt.yticks(rotation=0)  # 让纵坐标文字横着显示
print("绘制 随机森林 混淆矩阵：")
plt.show()

# 使用 GridSearchCV 进行超参数调优
rf_param_grid = {
    'n_estimators': [100, 200, 300, 500],  # 决策树数量
    'max_depth': [10, 20, 30, None],  # 即使单棵树很复杂、很深，整体模型也不会容易过拟合
    'min_samples_split': [2, 5, 10],  # 内部节点再划分所需的最小样本
    'min_samples_leaf': [1, 2, 4]  # 叶子节点上的最小样本数
}

# 使用3重交叉验证，训练模型
rf_grid_search = GridSearchCV(estimator=RandomForestClassifier(random_state=42),
                              param_grid=rf_param_grid, cv=3, n_jobs=-1)
rf_grid_search.fit(X_train, y_train)

# 输出最佳参数和最佳模型
print(f"最佳参数: {rf_grid_search.best_params_}")
best_rf_model = rf_grid_search.best_estimator_

# 最佳模型预测与评估
y_pred_best_rf = best_rf_model.predict(X_test)
print("随机森林 最佳模型分类报告:")
print(classification_report(y_test, y_pred_best_rf, digits=3))



# 对 随机森林 支持向量机 XGboost 三种方法进行可视化性能对比
# 获取性能指标
metrics_svm = precision_recall_fscore_support(y_test, y_pred_best_svm, average='binary')
metrics_xgb = precision_recall_fscore_support(y_test, y_pred_best_xgb, average='binary')
metrics_rf = precision_recall_fscore_support(y_test, y_pred_best_rf, average='binary')

# 获取准确率
acc_svm = accuracy_score(y_test, y_pred_best_svm)
acc_xgb = accuracy_score(y_test, y_pred_best_xgb)
acc_rf = accuracy_score(y_test, y_pred_best_rf)

# 准备绘图数据
svm_scores = [metrics_svm[0], metrics_svm[1], metrics_svm[2], acc_svm]
xgb_scores = [metrics_xgb[0], metrics_xgb[1], metrics_xgb[2], acc_xgb]
rf_scores = [metrics_rf[0], metrics_rf[1], metrics_rf[2], acc_rf]

labels = ['Precision(精确率)', 'Recall(召回率)', 'F1-score(F1分数)', 'Accuracy(准确率)']
x = np.arange(len(labels))
width = 0.25

# 绘制性能柱状图
plt.figure(figsize=(12, 6))
bars1 = plt.bar(x - width, svm_scores, width, label='SVM', color='lightgreen')
bars2 = plt.bar(x, xgb_scores, width, label='XGBoost', color='orange')
bars3 = plt.bar(x + width, rf_scores, width, label='随机森林', color='skyblue')

# 为每个柱子添加数值标签
for bars in [bars1, bars2, bars3]:
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2, height + 0.02, f'{height:.2f}',
                 ha='center', va='bottom', fontsize=10)

# 设置图形标题和标签
plt.ylabel('分数')
plt.title('分类性能指标对比')
plt.xticks(x, labels)
plt.ylim(0, 1.2)
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
print("绘制分类性能指标对比图：")
plt.show()

# 绘制 ROC 曲线 进行性能对比
# 因为SVM只分开正类和负类，因此默认不支持概率预测，需要使用probability=True获取概率预测值
svm_model_prob = SVC(kernel='rbf', C=10, gamma='auto', probability=True, random_state=42)
svm_model_prob.fit(X_train, y_train)

# 获取 分类模型对测试集每个样本预测为“正类”的概率
y_proba_rf = best_rf_model.predict_proba(X_test)[:, 1]
y_proba_svm = svm_model_prob.predict_proba(X_test)[:, 1]
y_proba_xgb = best_xgb_model.predict_proba(X_test)[:, 1]

# 计算 ROC 曲线
# 哪条曲线越靠近左上角，说明性能越好
fpr_rf, tpr_rf, _ = roc_curve(y_test, y_proba_rf)
fpr_svm, tpr_svm, _ = roc_curve(y_test, y_proba_svm)
fpr_xgb, tpr_xgb, _ = roc_curve(y_test, y_proba_xgb)
# 计算 AUC
# AUC 值越大，代表模型越擅长区分正负类
auc_rf = roc_auc_score(y_test, y_proba_rf)
auc_svm = roc_auc_score(y_test, y_proba_svm)
auc_xgb = roc_auc_score(y_test, y_proba_xgb)

# 绘图
plt.figure(figsize=(8, 6))
plt.plot(fpr_svm, tpr_svm, label=f'SVM (AUC = {auc_svm:.2f})', color='seagreen')
plt.plot(fpr_xgb, tpr_xgb, label=f'XGBoost (AUC = {auc_xgb:.2f})', color='orange')
plt.plot(fpr_rf, tpr_rf, label=f'随机森林 (AUC = {auc_rf:.2f})', color='steelblue')
plt.plot([0, 1], [0, 1], linestyle='--', color='gray')

plt.xlabel('假正率 (FPR)')  # FP/(FP+TN)
plt.ylabel('真正率 (TPR)')  # TP/(TP+FN)
plt.title('ROC 曲线对比')
plt.legend(loc='lower right')
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
print("绘制roc曲线对比图：")
plt.show()

# 随机森林算法 特征重要性分析
# 使用 RandomForestClassifier 自带的 feature_importances_ 属性来查看各特征对缺陷预测的贡献度。

# 计算每个特征对预测结果的重要性
feature_importance = best_rf_model.feature_importances_

# 创建一个数据框展示每个特征及其重要性
feature_df = pd.DataFrame({
    'Feature': X.columns,
    'Importance': feature_importance
}).sort_values(by='Importance', ascending=False)  # 按重要性降序排列

print("特征重要性:")
print(feature_df)

# 重命名列以展示为中文
feature_df_zh = feature_df.rename(columns={'Importance': '权重', 'Feature': '特征'})

# 绘制特征重要性条形图
plt.figure(figsize=(10, 6))
ax = sns.barplot(x='权重', y='特征', data=feature_df_zh)
plt.title('特征重要性')

max_weight = feature_df_zh['权重'].max()
plt.xlim(0, max_weight * 1.15)

# 在每个柱形条右侧添加数值标签
for i in range(len(feature_df_zh)):
    value = feature_df_zh.iloc[i]['权重']
    plt.text(value + 0.005, i, f'{value:.3f}', va='center', fontsize=10)

plt.tight_layout()
print("绘制特征重要性图：")
plt.show()
