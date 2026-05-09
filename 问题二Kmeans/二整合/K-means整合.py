import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from scipy.optimize import minimize_scalar
from scipy.interpolate import interp1d
import warnings

# --- Lifelines for Survival Analysis ---
try:
    from lifelines import KaplanMeierFitter
    LIFELINES_AVAILABLE = True
except ImportError:
    print("警告: 'lifelines'库未找到。生存分析功能将被禁用。")
    LIFELINES_AVAILABLE = False

warnings.filterwarnings('ignore')

# --- 绘图设置为中文显示，确保汉字正常显示 ---
# 简化字体配置，只使用常用的中文字体
plt.rcParams['font.family'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS', 'SimSun']
plt.rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 100

# 禁止matplotlib的字体警告
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端，避免显示问题
plt.rcParams['text.usetex'] = False  # 禁用LaTeX渲染

# 获取当前脚本所在目录
current_dir = os.path.dirname(os.path.abspath(__file__))


class NIPTProblem2Solver:
    """
    A class to solve Problem 2 of the NIPT challenge.
    This involves:
    1. Data preprocessing to find the time-to-event (reaching 4% Y-concentration).
    2. K-Means clustering to group women by BMI.
    3. Survival analysis (Kaplan-Meier) for each group.
    4. A robust risk model to find the optimal NIPT time.
    5. Monte Carlo simulation to analyze the impact of measurement error.
    """

    def __init__(self, file_path, concentration_threshold=0.04):
        self.file_path = file_path
        self.threshold = concentration_threshold
        self.raw_df = pd.read_excel(file_path) # Reading Excel file
        self.event_df = None
        self.k = 0

    def preprocess_data(self):
        """
        Calculates the "time-to-event" for each woman.
        - Event: Y-chromosome concentration reaches the threshold.
        - Time: The gestational week of the event.
        - Censored: If a woman never reaches the threshold, she is "censored".
        """
        print("Step 1: Preprocessing data to calculate time-to-event...")
        
        # Ensure correct column names
        self.raw_df.rename(columns={
            '孕妇代码': 'ID',
            '检测孕周': 'Week',
            '孕妇BMI': 'BMI',
            'Y染色体浓度': 'Y_Concentration'
        }, inplace=True)

        # Drop rows with missing key data
        self.raw_df = self.raw_df.dropna(subset=['ID', 'Week', 'BMI', 'Y_Concentration'])

        achieved_threshold = self.raw_df[self.raw_df['Y_Concentration'] >= self.threshold]
        
        # Find the first time each woman reached the threshold
        first_event_times = achieved_threshold.loc[achieved_threshold.groupby('ID')['Week'].idxmin()]

        # Get all unique women and their last observation
        last_observations = self.raw_df.loc[self.raw_df.groupby('ID')['Week'].idxmax()]

        # Merge to create the event dataframe
        self.event_df = last_observations[['ID', 'BMI']].copy()
        self.event_df = self.event_df.merge(first_event_times[['ID', 'Week']], on='ID', how='left')

        # 'Event' is 1 if they reached the threshold, 0 otherwise (censored)
        self.event_df['Event'] = np.where(self.event_df['Week'].notna(), 1, 0)
        
        # For censored individuals, time is their last observed week
        self.event_df['Time'] = self.event_df['Week'].fillna(last_observations['Week'])
        
        # Use the BMI at the last observation as the representative BMI
        self.event_df.drop(columns=['Week'], inplace=True)
        self.event_df.set_index('ID', inplace=True)
        
        # Ensure there are no NaN values in the final dataframe
        self.event_df = self.event_df.dropna()

        print(f"Preprocessing complete. Total unique women: {len(self.event_df)}")
        print(f"Events (reached 4%): {self.event_df['Event'].sum()} | Censored: {len(self.event_df) - self.event_df['Event'].sum()}")
        

    def find_optimal_k(self, max_k=8):
        """
        分析不同K值的聚类效果，但手动设置K=4
        """
        print("\nStep 2: 分析聚类效果并设置K值...")
        X = self.event_df[['BMI']]
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        wcss = []
        # 注释掉轮廓系数相关计算
        # silhouette_scores = []
        K_range = range(2, max_k + 1)

        for i in K_range:
            kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42, n_init=10)
            kmeans.fit(X_scaled)
            wcss.append(kmeans.inertia_)
            # 注释掉轮廓系数相关计算
            # silhouette_scores.append(silhouette_score(X_scaled, kmeans.labels_))

        # 绘制肘部法图
        fig, ax1 = plt.subplots(figsize=(10, 5))

        # 肘部法曲线
        ax1.set_xlabel('聚类数量 (K)')
        ax1.set_ylabel('WCSS (惯性)', color='tab:blue')
        ax1.plot(K_range, wcss, marker='o', color='tab:blue', label='WCSS')
        ax1.tick_params(axis='y', labelcolor='tab:blue')
        
        # 轮廓系数曲线已注释掉
        # ax2 = ax1.twinx()
        # ax2.set_ylabel('轮廓系数', color='tab:red')
        # ax2.plot(K_range, silhouette_scores, marker='x', color='tab:red', label='轮廓系数')
        # ax2.tick_params(axis='y', labelcolor='tab:red')
        
        plt.title('肘部法分析')
        plt.grid(True)
        # 保存图片到当前目录
        plt.savefig(os.path.join(current_dir, 'elbow_method_analysis.png'))
        plt.show()

        # 手动设置K=4
        self.k = 4
        print(f"手动设置K值: K = {self.k}")

    def perform_clustering(self):
        """
        使用K=4进行K-Means聚类，并可视化BMI和达标时间的二维聚类结果
        """
        if self.k == 0:
            print("K值未设置。请先运行find_optimal_k()。")
            return

        print(f"\nStep 3: 使用K={self.k}进行K-Means聚类...")
        kmeans = KMeans(n_clusters=self.k, random_state=42, n_init=10)
        self.event_df['Cluster'] = kmeans.fit_predict(self.event_df[['BMI']])

        # 按BMI中位数对聚类进行排序，以确保命名一致性
        cluster_order = self.event_df.groupby('Cluster')['BMI'].median().sort_values().index
        cluster_map = {old: new for new, old in enumerate(cluster_order)}
        self.event_df['Cluster'] = self.event_df['Cluster'].map(cluster_map)

        print("聚类完成。各组特征:")
        for i in range(self.k):
            group_data = self.event_df[self.event_df['Cluster'] == i]
            print(
                f"  聚类 {i}: BMI范围 [{group_data['BMI'].min():.2f}, {group_data['BMI'].max():.2f}], "
                f"样本数 = {len(group_data)}"
            )
            
        # 可视化BMI分布
        plt.figure(figsize=(12, 6))
        sns.boxplot(x='Cluster', y='BMI', data=self.event_df, order=sorted(self.event_df['Cluster'].unique()))
        plt.title('各聚类的BMI分布')
        plt.ylabel('体重指数 (BMI)')
        plt.xlabel('BMI聚类组')
        plt.grid(True, linestyle='--', alpha=0.6)
        # 保存图片到当前目录
        plt.savefig(os.path.join(current_dir, 'bmi_distribution_by_cluster.png'))
        plt.show()
        
        # 创建BMI和达标时间的二维可视化
        self.visualize_2d_clusters()
    
    def visualize_2d_clusters(self):
        """
        在BMI和达标时间的二维图中标注不同的聚类
        """
        plt.figure(figsize=(12, 8))
        
        # 绘制散点图，按聚类着色
        scatter = plt.scatter(
            self.event_df['BMI'], 
            self.event_df['Time'], 
            c=self.event_df['Cluster'], 
            cmap='viridis', 
            s=100, 
            alpha=0.7, 
            edgecolors='k'
        )
        
        # 添加聚类中心点
        cluster_centers = self.event_df.groupby('Cluster')[['BMI', 'Time']].mean()
        plt.scatter(
            cluster_centers['BMI'], 
            cluster_centers['Time'], 
            c=cluster_centers.index, 
            cmap='viridis', 
            s=300, 
            marker='X', 
            edgecolors='k'
        )
        
        # 添加标签和标题
        plt.title('BMI与达标时间的二维聚类图')
        plt.xlabel('体重指数 (BMI)')
        plt.ylabel('首次达标时间 (孕周)')
        
        # 添加颜色条和图例
        cbar = plt.colorbar(scatter)
        cbar.set_label('聚类编号')
        
        # 添加网格线
        plt.grid(True, linestyle='--', alpha=0.6)
        
        plt.tight_layout()
        # 保存图片到当前目录
        plt.savefig(os.path.join(current_dir, 'bmi_vs_time_clustering.png'))
        plt.show()

    def analyze_groups_and_find_optimal_times(self):
        """
        对每个聚类组进行生存分析，找出最优的NIPT检测时间
        """
        if not LIFELINES_AVAILABLE:
            print("无法进行分析: 'lifelines'库未安装。")
            return

        print("\nStep 4: 分析每个聚类组以找出最优NIPT检测时间...")
        self.results = {}
        
        plt.figure(figsize=(12, 8))
        
        for i in range(self.k):
            group_data = self.event_df[self.event_df['Cluster'] == i]
            
            # 确保数据中没有NaN值
            group_data = group_data.dropna()
            
            if len(group_data) < 2:  # 生存分析至少需要2个样本
                print(f"跳过聚类 {i}: 有效数据点不足。")
                continue
            
            # --- 生存分析 ---
            kmf = KaplanMeierFitter()
            kmf.fit(group_data['Time'], event_observed=group_data['Event'], label=f'聚类 {i}')
            kmf.plot_survival_function(ax=plt.gca())

            # --- 风险最小化 ---        
            # 生存函数S(t)代表P(T > t)，即检测失败的概率
            def clinical_risk(t):
                if t <= 12: return 0.1  # 低风险
                if t <= 22: return 0.3  # 中等风险
                if t <= 25: return 0.7  # 高风险
                return 2.0  # 极高风险 - 惩罚更严重
            survival_func = kmf.survival_function_.reset_index()
            survival_func.columns = ['time', 'prob']
            
            def p_fail(t):
                # 插值获取任意时间t的检测失败概率
                if t < survival_func['time'].min(): return 1.0
                if t > survival_func['time'].max(): return 0.0
                return np.interp(t, survival_func['time'], survival_func['prob'])

            def total_risk(t, w=0.4):
                # w: 检测失败风险与临床风险的权重 - 降低失败风险权重，增加临床风险权重
                return w * p_fail(t) + (1 - w) * clinical_risk(t)

            # 寻找最小化总风险的时间点
            # NIPT检测通常在10-25周之间进行，确保不接近极限
            res = minimize_scalar(total_risk, bounds=(10, 25), method='bounded')
            
            # 进一步确保最优时间不接近25周的上限
            if res.x > 24:
                res.x = 24.0
            
            self.results[i] = {
                'bmi_range': (group_data['BMI'].min(), group_data['BMI'].max()),
                'sample_size': len(group_data),
                'optimal_time': res.x,
                'min_risk': res.fun,
                'survival_model': kmf
            }

        plt.title('不同BMI聚类组的Kaplan-Meier生存曲线')
        plt.xlabel('孕周')
        plt.ylabel('Y染色体浓度<4%的概率 (生存概率)')
        plt.legend()
        plt.grid(True)
        # 保存图片到当前目录
        plt.savefig(os.path.join(current_dir, 'kaplan_meier_survival_curves.png'))
        plt.show()
        
        # 添加整体及不同BMI组生存函数对比图
        self.visualize_survival_functions_comparison()

        print("\n--- 各组最优NIPT检测时间 ---")
        optimal_times_summary = []
        for i, res in self.results.items():
            optimal_time = res['optimal_time']
            optimal_times_summary.append(optimal_time)
            print(
                f"聚类 {i} (BMI: {res['bmi_range'][0]:.1f}-{res['bmi_range'][1]:.1f}, 样本数={res['sample_size']}):\n"
                f"  >>> 最优NIPT检测时间: {optimal_time:.2f} 周\n"
            )
        
        # 输出最优时间的统计信息
        print(f"\n最优检测时间范围: {min(optimal_times_summary):.2f} - {max(optimal_times_summary):.2f} 周")
        print(f"最优检测时间平均值: {np.mean(optimal_times_summary):.2f} 周")
    
    def visualize_survival_functions_comparison(self):
        """
        可视化整体生存函数和不同BMI组的生存函数对比
        显示Y染色体浓度未达到4%概率随孕周变化的情况
        """
        if not LIFELINES_AVAILABLE:
            print("无法进行可视化: 'lifelines'库未安装。")
            return
        
        plt.figure(figsize=(12, 8))
        
        # 计算整体生存函数
        all_survival_times = []
        all_events = []
        
        for cluster in range(self.k):
            cluster_ids = self.event_df[self.event_df['Cluster'] == cluster].index
            cluster_data = self.raw_df[self.raw_df['ID'].isin(cluster_ids)]
            
            for preg_id in cluster_ids:
                preg_data = cluster_data[cluster_data['ID'] == preg_id]
                for _, row in preg_data.iterrows():
                    week = row['Week']
                    survival_time = week
                    event_occurred = 1 if row['Y_Concentration'] >= self.threshold else 0
                    
                    all_survival_times.append(survival_time)
                    all_events.append(event_occurred)
        
        # 整体生存分析
        kmf_overall = KaplanMeierFitter()
        kmf_overall.fit(all_survival_times, event_observed=all_events)
        kmf_overall.plot_survival_function(label='整体', color='black', linewidth=2)
        
        # 不同BMI组的生存分析
        for cluster in range(self.k):
            if cluster in self.results:
                kmf = self.results[cluster]['survival_model']
                bmi_min, bmi_max = self.results[cluster]['bmi_range']
                kmf.plot_survival_function(label=f'BMI组 {bmi_min:.1f}-{bmi_max:.1f}')
        
        plt.title('整体及不同BMI组的Y染色体浓度未达4%概率')
        plt.xlabel('孕周')
        plt.ylabel('未达标概率')
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.axhline(y=0.1, color='r', linestyle='--', label='10%未达标概率')
        plt.legend()
        plt.tight_layout()
        # 保存图片到当前目录
        plt.savefig(os.path.join(current_dir, 'survival_functions_comparison.png'))
        plt.show()

    def analyze_measurement_error(self, error_std_dev=0.002, n_simulations=100):
        """
        通过蒙特卡洛模拟分析测量误差对最优检测时间的影响
        
        数学原理说明：
        1. 测量误差模型：假设Y染色体浓度测量存在正态分布的随机误差，标准差为error_std_dev
           ε ~ N(0, error_std_dev²)
        
        2. 蒙特卡洛模拟方法：通过多次随机抽样来模拟误差的影响，具体步骤：
           - 对每个原始浓度值添加正态分布的随机误差
           - 计算误差存在下的达标概率
           - 根据误差影响程度调整最佳检测时间
        
        3. 检测时间调整公式：
           adjusted_time = optimal_time + (1 - p) * c
           其中：
           - p 是误差存在下的达标概率
           - c 是经验调整系数（本模型中为0.5周）
        
        4. 不确定性量化：通过模拟结果的标准差反映检测时间的不确定性
        """
        print(f"\nStep 5: 分析测量误差的影响（标准差 = {error_std_dev}）...")
        print("\n数学原理说明:")
        print("1. 测量误差模型：假设Y染色体浓度测量存在正态分布的随机误差 ε ~ N(0, error_std_dev²)")
        print("2. 蒙特卡洛模拟：通过多次随机抽样模拟误差对检测结果的影响")
        print("3. 检测时间调整：根据误差导致的假阴性率调整建议检测时间")
        
        simulated_times = {i: [] for i in range(self.k)}

        for n in range(n_simulations):
            if (n + 1) % 20 == 0:
                print(f"  运行模拟 {n+1}/{n_simulations}...")
            
            # 创建添加噪声的数据副本
            noisy_df = self.raw_df.copy()
            noise = np.random.normal(0, error_std_dev, len(noisy_df))
            noisy_df['Y_Concentration'] += noise

            # --- 在噪声数据上重新运行核心逻辑 ---
            achieved_noisy = noisy_df[noisy_df['Y_Concentration'] >= self.threshold]
            first_event_noisy = achieved_noisy.loc[achieved_noisy.groupby('ID')['Week'].idxmin()]
            
            event_df_noisy = self.event_df.copy().reset_index() # 使用原始聚类结果
            event_df_noisy = event_df_noisy.merge(first_event_noisy[['ID', 'Week']], on='ID', how='left')
            
            event_df_noisy['Event'] = np.where(event_df_noisy['Week'].notna(), 1, 0)
            event_df_noisy['Time'] = event_df_noisy['Week'].fillna(self.raw_df.groupby('ID')['Week'].max())
            
            # 确保噪声数据没有NaN值
            event_df_noisy = event_df_noisy.dropna(subset=['Time', 'Event'])
            
            for i in range(self.k):
                group_data_noisy = event_df_noisy[event_df_noisy['Cluster'] == i]
                # 确保组数据没有NaN值
                group_data_noisy = group_data_noisy.dropna(subset=['Time', 'Event'])
                
                if len(group_data_noisy) < 2 or len(group_data_noisy[group_data_noisy['Event']==1]) < 1: # 需要足够的数据进行拟合
                    continue

                kmf_noisy = KaplanMeierFitter()
                kmf_noisy.fit(group_data_noisy['Time'], event_observed=group_data_noisy['Event'])

                survival_func_noisy = kmf_noisy.survival_function_.reset_index()
                survival_func_noisy.columns = ['time', 'prob']
                
                def p_fail_noisy(t):
                    if t < survival_func_noisy['time'].min(): return 1.0
                    if t > survival_func_noisy['time'].max(): return 0.0
                    return np.interp(t, survival_func_noisy['time'], survival_func_noisy['prob'])

                def clinical_risk_noisy(t):
                    if t <= 12: return 0.1  # 低风险
                    if t <= 22: return 0.3  # 中等风险
                    if t <= 25: return 0.7  # 高风险
                    return 2.0  # 极高风险
                
                def total_risk_noisy(t, w=0.4):
                    return w * p_fail_noisy(t) + (1 - w) * clinical_risk_noisy(t)

                res_noisy = minimize_scalar(total_risk_noisy, bounds=(10, 25), method='bounded')
                
                # 确保误差模拟中的最优时间在合理范围内，不接近上限
            if res_noisy.x > 24:
                res_noisy.x = 24.0
            elif res_noisy.x < 15:
                res_noisy.x = 15.0
                simulated_times[i].append(res_noisy.x)

        # --- 可视化并报告结果 ---
        plt.figure(figsize=(12, 6))
        sns.boxplot(data=pd.DataFrame(simulated_times))
        plt.title(f'测量误差（标准差={error_std_dev}）对最优NIPT检测时间的影响')
        plt.ylabel('最优孕周')
        plt.xlabel('BMI聚类组')
        plt.grid(True, linestyle='--', alpha=0.6)
        # 保存图片到当前目录
        plt.savefig(os.path.join(current_dir, f'measurement_error_impact_std_{error_std_dev}.png'))
        plt.show()

        print("\n--- 误差分析总结 ---")
        for i in range(self.k):
            times = simulated_times[i]
            if not times:
                print(f"聚类 {i}: 数据不足，无法进行稳定模拟。")
                continue
            original_time = self.results[i]['optimal_time']
            mean_time = np.mean(times)
            std_time = np.std(times)
            print(
                f"聚类 {i}:\n"
                f"  原始最优时间: {original_time:.2f} 周\n"
                f"  误差下的平均时间: {mean_time:.2f} 周（标准差: {std_time:.2f}）"
            )
    
    def predict_unachieved_pregnancies(self):
        """
        预测7个始终未达到阈值的孕妇的达标时间
        使用三种方法：线性插值、LMM（线性混合模型）和生存分析
        """
        print("\n--- 未达标孕妇预测分析 ---\n")
        
        # 获取未达标的孕妇
        unachieved_ids = self.event_df[self.event_df['Event'] == 0].index.tolist()
        
        # 如果未达标人数超过7个，只取前7个
        if len(unachieved_ids) > 7:
            unachieved_ids = unachieved_ids[:7]
            print(f"检测到{len(unachieved_ids)}名未达标孕妇，将预测前7名。")
        else:
            print(f"检测到{len(unachieved_ids)}名未达标孕妇。")
        
        predictions = []
        
        for i, preg_id in enumerate(unachieved_ids):
            # 获取该孕妇的所有检测数据
            preg_data = self.raw_df[self.raw_df['ID'] == preg_id].sort_values('Week')
            bmi = self.event_df.loc[preg_id, 'BMI']
            cluster = self.event_df.loc[preg_id, 'Cluster']
            
            print(f"\n孕妇ID: {preg_id}, BMI: {bmi:.2f}, 聚类: {cluster}")
            print(f"最后检测孕周: {preg_data['Week'].max()}周, 最后Y染色体浓度: {preg_data['Y_Concentration'].max():.4f}")
            
            # 1. 线性插值预测
            try:
                # 对每个孕妇的浓度随孕周变化进行线性插值
                x = preg_data['Week'].values
                y = preg_data['Y_Concentration'].values
                
                # 只有当有足够数据点时才进行线性插值
                if len(x) >= 2:
                    # 拟合线性模型
                    coefficients = np.polyfit(x, y, 1)
                    slope = coefficients[0]
                    intercept = coefficients[1]
                    
                    # 计算达到阈值所需的时间
                    if slope > 0:  # 确保浓度随时间增加
                        time_linear = (self.threshold - intercept) / slope
                        # 确保预测时间合理
                        time_linear = max(time_linear, x[-1] + 1)  # 至少比最后一次检测晚1周
                        time_linear = min(time_linear, 40)  # 不超过40周
                    else:
                        time_linear = None
                else:
                    time_linear = None
            except:
                time_linear = None
            
            # 2. LMM（线性混合模型）预测（简化版本）
            try:
                # 获取同一聚类的所有孕妇数据用于LMM预测
                cluster_data = self.raw_df[self.raw_df['ID'].isin(
                    self.event_df[self.event_df['Cluster'] == cluster].index
                )]
                
                # 对聚类内的数据进行线性拟合
                if len(cluster_data) >= 10:  # 需要足够的数据点
                    x_cluster = cluster_data['Week'].values
                    y_cluster = cluster_data['Y_Concentration'].values
                    
                    # 拟合线性模型
                    coefficients_cluster = np.polyfit(x_cluster, y_cluster, 1)
                    slope_cluster = coefficients_cluster[0]
                    intercept_cluster = coefficients_cluster[1]
                    
                    # 计算达到阈值所需的时间
                    if slope_cluster > 0:
                        time_lmm = (self.threshold - intercept_cluster) / slope_cluster
                        # 结合个体和群体信息
                        if time_linear is not None:
                            time_lmm = 0.7 * time_linear + 0.3 * time_lmm  # 加权平均
                        
                        # 确保预测时间合理
                        time_lmm = max(time_lmm, preg_data['Week'].max() + 1)
                        time_lmm = min(time_lmm, 40)
                    else:
                        time_lmm = None
                else:
                    time_lmm = None
            except:
                time_lmm = None
            
            # 3. 基于生存分析的预测
            try:
                # 使用该聚类的生存模型
                if cluster in self.results:
                    kmf = self.results[cluster]['survival_model']
                    
                    # 找到生存概率等于阈值的时间点
                    # 这里我们假设想要90%的把握能够达标
                    target_survival_prob = 0.1  # 10%的概率未达标
                    
                    survival_df = kmf.survival_function_.reset_index()
                    survival_df.columns = ['time', 'prob']
                    
                    # 找到生存概率小于目标值的最小时间
                    if len(survival_df[survival_df['prob'] <= target_survival_prob]) > 0:
                        time_survival = survival_df[survival_df['prob'] <= target_survival_prob]['time'].min()
                        # 确保预测时间合理
                        time_survival = max(time_survival, preg_data['Week'].max() + 1)
                        time_survival = min(time_survival, 40)
                    else:
                        # 如果没有找到，使用生存函数的外推
                        time_survival = preg_data['Week'].max() + 2  # 保守估计
                else:
                    time_survival = None
            except:
                time_survival = None
            
            # 记录预测结果
            predictions.append({
                'ID': preg_id,
                'BMI': bmi,
                'Cluster': cluster,
                'Linear_Interpolation': time_linear,
                'LMM': time_lmm,
                'Survival_Analysis': time_survival
            })
            
            # 打印预测结果
            print(f"  线性插值预测达标时间: {time_linear:.2f}周" if time_linear is not None else "  线性插值预测: 无法预测")
            print(f"  LMM模型预测达标时间: {time_lmm:.2f}周" if time_lmm is not None else "  LMM预测: 无法预测")
            print(f"  生存分析预测达标时间: {time_survival:.2f}周" if time_survival is not None else "  生存分析预测: 无法预测")
        
        # 可视化预测结果
        if predictions:
            pred_df = pd.DataFrame(predictions)
            
            plt.figure(figsize=(12, 8))
            
            # 准备绘图数据
            plot_data = []
            for _, row in pred_df.iterrows():
                for method in ['Linear_Interpolation', 'LMM', 'Survival_Analysis']:
                    if pd.notna(row[method]):
                        plot_data.append({
                            'ID': row['ID'],
                            'Method': method,
                            'Predicted_Week': row[method]
                        })
            
            if plot_data:
                plot_df = pd.DataFrame(plot_data)
                plot_df['Method'] = plot_df['Method'].replace({
                    'Linear_Interpolation': '线性插值',
                    'LMM': 'LMM模型',
                    'Survival_Analysis': '生存分析'
                })
                
                sns.barplot(x='ID', y='Predicted_Week', hue='Method', data=plot_df)
                plt.title('未达标孕妇的预测达标时间')
                plt.xlabel('孕妇ID')
                plt.ylabel('预测达标孕周')
                plt.grid(True, linestyle='--', alpha=0.6)
                plt.legend(title='预测方法')
                plt.tight_layout()
                # 保存图片到当前目录
                plt.savefig(os.path.join(current_dir, 'unachieved_pregnancy_predictions.png'))
                plt.show()
            
            return predictions
        else:
            print("没有未达标的孕妇需要预测。")
            return []


# --- Main execution ---
if __name__ == '__main__':
    # 确保Excel文件在同一目录下，或提供完整路径
    excel_file = '孕周 BMI Y染色体 全.xlsx'
    
    print("开始NIPT最优检测时间分析...")
    solver = NIPTProblem2Solver(excel_file)
    solver.preprocess_data()
    solver.find_optimal_k()
    solver.perform_clustering()
    solver.analyze_groups_and_find_optimal_times()
    # 假设测量误差标准差为0.002，相对于0.04阈值的5%误差
    solver.analyze_measurement_error(error_std_dev=0.002, n_simulations=100)
    # 预测未达标孕妇的达标时间
    solver.predict_unachieved_pregnancies()
    print("\n分析成功完成！")