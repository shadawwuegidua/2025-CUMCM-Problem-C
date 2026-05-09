import pandas as pd
from sklearn.cluster import KMeans
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

# 1. 数据读取与预处理
# 读取 Excel 文件
df = pd.read_excel('孕周 BMI Y染色体 全.xlsx')  

# 筛选男胎孕妇（假设Y染色体浓度非空即为男胎，可根据实际情况调整筛选条件）
df_male = df.dropna(subset=['Y染色体浓度'])  

# 按孕妇代码分组，记录每个孕妇的检测孕周和Y染色体浓度
grouped = df_male.groupby('孕妇代码')  

# 存储每个孕妇的达标时间（首次Y染色体浓度≥0.04的孕周）
达标时间_dict = {}
for code, group in grouped:
    # 按检测孕周升序排列
    group_sorted = group.sort_values('检测孕周')  
    # 找到首次Y染色体浓度≥0.04的行
    达标_row = group_sorted[group_sorted['Y染色体浓度'] >= 0.04]
    if not 达标_row.empty:
        # 记录首次达标的孕周
        达标时间_dict[code] = 达标_row.iloc[0]['检测孕周']  
    else:
        # 若始终未达标，标记为None（后续可处理或排除）
        达标时间_dict[code] = None  

# 过滤出有达标时间的孕妇
valid_codes = [code for code, time in 达标时间_dict.items() if time is not None]  
df_valid = df_male[df_male['孕妇代码'].isin(valid_codes)]  

# 提取每个孕妇的BMI（取该孕妇所有记录中BMI的均值，也可根据需求取特定值）
bmi_dict = {}
for code in valid_codes:
    # 计算该孕妇所有记录的BMI均值
    bmi_mean = df_valid[df_valid['孕妇代码'] == code]['孕妇BMI'].mean()  
    bmi_dict[code] = bmi_mean  

# 构建用于聚类的数据集：孕妇代码、BMI、达标时间
data_for_clustering = pd.DataFrame({
    '孕妇代码': list(bmi_dict.keys()),
    'BMI': list(bmi_dict.values()),
    '达标时间': [达标时间_dict[code] for code in bmi_dict.keys()]
})

# 2. 确定K值（肘部法）
X = data_for_clustering[['BMI']].values  
sse = []
# 尝试K从2到8
for k in range(2, 9):  
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(X)
    # 计算组内平方和
    sse.append(kmeans.inertia_)  

# 绘制肘部图
plt.figure(figsize=(8, 6))
plt.plot(range(2, 9), sse, marker='o')
plt.xlabel('K值（聚类数）')
plt.ylabel('SSE（组内平方和）')
plt.title('肘部法确定K值')
plt.show()

# 手动选择K值（根据肘部图，这里假设选择K=3，实际需根据图调整）
k_selected = 3  

# 3. 执行K-means聚类
kmeans = KMeans(n_clusters=k_selected, random_state=42)
data_for_clustering['cluster'] = kmeans.fit_predict(X)  

# 4. 分析每个聚类组，确定最佳NIPT时点
cluster_groups = data_for_clustering.groupby('cluster')
result = []
for cluster, group in cluster_groups:
    # 该组BMI的范围
    bmi_min = group['BMI'].min()  
    bmi_max = group['BMI'].max()
    # 该组达标时间的最小值（最保守的最佳时点）
    best_time = group['达标时间'].min()  
    # 该组达标时间的25%分位数（平衡风险和早期检测）
    best_time_25 = group['达标时间'].quantile(0.25)  
    result.append({
        '聚类组': cluster,
        'BMI区间': f'[{bmi_min:.2f}, {bmi_max:.2f}]',
        '最保守最佳时点（周）': best_time,
        '25%分位数最佳时点（周）': best_time_25
    })

# 转换为DataFrame展示结果
result_df = pd.DataFrame(result)
print(result_df)

# 5. 分析检测误差的影响（模拟误差）
error_level = 0.5  # 误差范围（周）
error_results = []
for cluster, group in cluster_groups:
    # 生成带误差的达标时间（正态分布，均值为原达标时间，标准差为error_level/3）
    error_times = np.random.normal(group['达标时间'], error_level / 3)  
    # 计算带误差后的最佳时点（最小值）
    error_best_time = error_times.min()  
    error_results.append({
        '聚类组': cluster,
        '带误差后最保守最佳时点（周）': error_best_time
    })

error_result_df = pd.DataFrame(error_results)
print("\n带检测误差后的最保守最佳时点：")
print(error_result_df)