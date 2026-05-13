import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from scipy.optimize import minimize_scalar
from scipy.interpolate import interp1d
import warnings

# 生存分析相关导入
try:
    from lifelines import KaplanMeierFitter, CoxPHFitter
    from lifelines.statistics import logrank_test
    LIFELINES_AVAILABLE = True
except ImportError:
    print("警告: lifelines库未安装，生存分析功能将不可用")
    LIFELINES_AVAILABLE = False

warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 100

class NIPTProblem2Solver:
    """
    修正版NIPT问题2求解器
    
    主要改进：
    1. 修复文件读取问题
    2. 改进BMI分组方法（考虑BMI和达标时间的关系）
    3. 修正风险权重计算（线性趋势）
    4. 优化最佳时点计算
    5. 增强可视化功能
    """

    def __init__(self, file_path, concentration_threshold=0.04):
        self.file_path = file_path
        self.threshold = concentration_threshold
        self.raw_df = None
        self.event_df = None
        self.k = 0
        self.results = {}
        self.prediction_results = {}

    def preprocess_data(self):
        """
        数据预处理：计算每个孕妇的达标时间
        """
        print("步骤1: 数据预处理，计算达标时间...")
        
        try:
            # 读取Excel文件
            self.raw_df = pd.read_excel(self.file_path)
            print(f"成功读取数据，共{len(self.raw_df)}行")
        except Exception as e:
            print(f"文件读取失败: {e}")
            return False
        
        # 重命名列名
        self.raw_df.rename(columns={
            '孕妇代码': 'ID',
            '检测孕周': 'Week',
            '孕妇BMI': 'BMI',
            'Y染色体浓度': 'Y_Concentration'
        }, inplace=True)

        # 删除关键数据缺失的行
        self.raw_df = self.raw_df.dropna(subset=['ID', 'Week', 'BMI', 'Y_Concentration'])
        print(f"清理后数据量: {len(self.raw_df)}")

        # 筛选男胎孕妇（Y染色体浓度不为空）
        male_data = self.raw_df.dropna(subset=['Y_Concentration'])
        print(f"男胎孕妇数据量: {len(male_data)}")

        # 找到达到阈值的孕妇
        achieved_threshold = male_data[male_data['Y_Concentration'] >= self.threshold]
        
        # 找到每个孕妇首次达到阈值的时间
        first_event_times = achieved_threshold.loc[achieved_threshold.groupby('ID')['Week'].idxmin()]

        # 获取所有孕妇的最后观察时间
        last_observations = male_data.loc[male_data.groupby('ID')['Week'].idxmax()]

        # 创建事件数据框
        self.event_df = last_observations[['ID', 'BMI']].copy()
        self.event_df = self.event_df.merge(first_event_times[['ID', 'Week']], on='ID', how='left')

        # 事件标记：1表示达到阈值，0表示删失
        self.event_df['Event'] = np.where(self.event_df['Week'].notna(), 1, 0)
        
        # 时间：达到阈值的时间或最后观察时间
        self.event_df['Time'] = self.event_df['Week'].fillna(last_observations['Week'])
        
        # 清理数据
        self.event_df.drop(columns=['Week'], inplace=True)
        self.event_df.set_index('ID', inplace=True)
        self.event_df = self.event_df.dropna()

        print(f"预处理完成。总孕妇数: {len(self.event_df)}")
        print(f"达标事件数: {self.event_df['Event'].sum()}")
        print(f"删失数: {len(self.event_df) - self.event_df['Event'].sum()}")
        
        return True

    def predict_missing_times(self):
        """
        为未达标的孕妇预测达标时间
        """
        print("\n步骤1.5: 为未达标孕妇预测达标时间...")
        
        # 获取未达标孕妇
        censored_data = self.event_df[self.event_df['Event'] == 0]
        print(f"未达标孕妇数量: {len(censored_data)}")
        
        if len(censored_data) == 0:
            print("所有孕妇都已达标，无需预测")
            return
        
        prediction_results = {}
        
        for idx, row in censored_data.iterrows():
            code = idx
            print(f"正在预测孕妇 {code}...")
            
            # 获取该孕妇的详细数据
            woman_data = self.raw_df[self.raw_df['ID'] == code].sort_values('Week')
            
            predictions = {}
            
            # 1. 线性插值法
            pred_linear = self._linear_prediction(woman_data)
            if pred_linear is not None:
                predictions['linear'] = pred_linear
                print(f"  Linear预测: {pred_linear:.2f}周")
            
            # 2. 基于BMI的预测
            pred_bmi = self._bmi_based_prediction(woman_data)
            if pred_bmi is not None:
                predictions['bmi_based'] = pred_bmi
                print(f"  BMI-based预测: {pred_bmi:.2f}周")
            
            if predictions:
                prediction_results[code] = predictions
                # 使用平均值更新数据
                predicted_time = np.mean(list(predictions.values()))
                self.event_df.loc[code, 'Time'] = predicted_time
                self.event_df.loc[code, 'Event'] = 1  # 标记为事件发生
                print(f"  预测完成: {predictions}")
            else:
                print(f"  所有方法预测失败")
        
        self.prediction_results = prediction_results
        print(f"成功预测 {len(prediction_results)} 个未达标孕妇的达标时间")

    def _linear_prediction(self, woman_data, target_concentration=0.04):
        """
        线性插值预测
        """
        if len(woman_data) < 2:
            return None
        
        weeks = woman_data['Week'].values
        concentrations = woman_data['Y_Concentration'].values
        
        # 检查是否已经达标
        if max(concentrations) >= target_concentration:
            return float(weeks[concentrations >= target_concentration][0])
        
        # 检查是否有上升趋势
        if concentrations[-1] <= concentrations[0]:
            return None
        
        # 使用线性插值预测
        try:
            f = interp1d(concentrations, weeks, kind='linear', bounds_error=False, fill_value='extrapolate')
            predicted_week = f(target_concentration)
            
            if predicted_week > max(weeks) and predicted_week < 30:
                return float(predicted_week)
        except:
            pass
        
        return None

    def _bmi_based_prediction(self, woman_data):
        """
        基于BMI的预测方法
        """
        bmi = woman_data['BMI'].iloc[0]
        
        # 基于BMI的简单线性关系
        # 高BMI通常达标更晚
        estimated_week = 12 + (bmi - 20) * 0.3
        
        # 确保在合理范围内
        estimated_week = max(10, min(30, estimated_week))
        
        return float(estimated_week)

    def calculate_risk_weight(self, week):
        """
        根据孕周计算风险权重（线性趋势）
        小于12周风险权重为0，大于28周风险权重为1，中间线性插值
        """
        if week < 12:
            return 0.0
        elif week > 28:
            return 1.0
        else:
            # 线性插值：12周时为0，28周时为1
            return (week - 12) / (28 - 12)

    def find_optimal_k(self, max_k=8):
        """
        使用肘部法和轮廓系数法确定最佳K值
        """
        print("\n步骤2: 确定最佳BMI分组数量...")
        
        # 使用BMI和达标时间进行聚类
        X = self.event_df[['BMI', 'Time']].values
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        wcss = []
        silhouette_scores = []
        K_range = range(2, max_k + 1)

        for i in K_range:
            kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42, n_init=10)
            kmeans.fit(X_scaled)
            wcss.append(kmeans.inertia_)
            silhouette_scores.append(silhouette_score(X_scaled, kmeans.labels_))

        # 绘制K值选择图
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

        # 肘部法图
        ax1.plot(K_range, wcss, marker='o', color='tab:blue')
        ax1.set_xlabel('聚类数量 (K)')
        ax1.set_ylabel('WCSS (惯性)', color='tab:blue')
        ax1.set_title('肘部法')
        ax1.grid(True)
        
        # 轮廓系数图
        ax2.plot(K_range, silhouette_scores, marker='x', color='tab:red')
        ax2.set_xlabel('聚类数量 (K)')
        ax2.set_ylabel('轮廓系数', color='tab:red')
        ax2.set_title('轮廓系数法')
        ax2.grid(True)
        
        plt.tight_layout()
        plt.savefig('k_selection_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()

        # 选择最佳K值（优先考虑轮廓系数）
        self.k = K_range[np.argmax(silhouette_scores)]
        print(f"基于轮廓系数选择最佳K值: K = {self.k}")

    def perform_clustering(self):
        """
        执行K-means聚类
        """
        if self.k == 0:
            print("请先运行find_optimal_k()确定K值")
            return

        print(f"\n步骤3: 执行K-means聚类 (K={self.k})...")
        
        # 使用BMI和达标时间进行聚类
        X = self.event_df[['BMI', 'Time']].values
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        kmeans = KMeans(n_clusters=self.k, random_state=42, n_init=10)
        self.event_df['Cluster'] = kmeans.fit_predict(X_scaled)

        # 按BMI中位数排序聚类
        cluster_order = self.event_df.groupby('Cluster')['BMI'].median().sort_values().index
        cluster_map = {old: new for new, old in enumerate(cluster_order)}
        self.event_df['Cluster'] = self.event_df['Cluster'].map(cluster_map)

        print("聚类完成。各组特征:")
        for i in range(self.k):
            group_data = self.event_df[self.event_df['Cluster'] == i]
            print(
                f"  组 {i}: BMI范围 [{group_data['BMI'].min():.2f}, {group_data['BMI'].max():.2f}], "
                f"达标时间范围 [{group_data['Time'].min():.2f}, {group_data['Time'].max():.2f}], "
                f"样本数 = {len(group_data)}"
            )
            
        # 可视化聚类结果
        self._visualize_clustering()

    def _visualize_clustering(self):
        """
        可视化聚类结果
        """
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        # BMI分布箱线图
        sns.boxplot(x='Cluster', y='BMI', data=self.event_df, ax=axes[0])
        axes[0].set_title('各组的BMI分布')
        axes[0].set_ylabel('BMI')
        axes[0].set_xlabel('BMI分组')
        axes[0].grid(True, linestyle='--', alpha=0.6)
        
        # BMI vs 达标时间散点图
        colors = plt.cm.Set3(np.linspace(0, 1, self.k))
        for i in range(self.k):
            group_data = self.event_df[self.event_df['Cluster'] == i]
            axes[1].scatter(group_data['BMI'], group_data['Time'], 
                          c=[colors[i]], label=f'组 {i}', alpha=0.7)
        
        axes[1].set_xlabel('BMI')
        axes[1].set_ylabel('达标时间 (周)')
        axes[1].set_title('BMI vs 达标时间聚类结果')
        axes[1].legend()
        axes[1].grid(True, linestyle='--', alpha=0.6)
        
        plt.tight_layout()
        plt.savefig('clustering_results.png', dpi=300, bbox_inches='tight')
        plt.show()

    def analyze_groups_and_find_optimal_times(self):
        """
        分析各组并找到最佳NIPT时点
        """
        if not LIFELINES_AVAILABLE:
            print("无法执行分析: lifelines库未安装")
            return

        print("\n步骤4: 分析各组并计算最佳NIPT时点...")
        self.results = {}
        
        plt.figure(figsize=(12, 8))
        
        for i in range(self.k):
            group_data = self.event_df[self.event_df['Cluster'] == i]
            group_data = group_data.dropna()
            
            if len(group_data) < 2:
                print(f"跳过组 {i}: 数据点不足")
                continue
            
            # 生存分析
            kmf = KaplanMeierFitter()
            kmf.fit(group_data['Time'], event_observed=group_data['Event'], label=f'组 {i}')
            kmf.plot_survival_function(ax=plt.gca())

            # 风险最小化
            survival_func = kmf.survival_function_.reset_index()
            survival_func.columns = ['time', 'prob']
            
            def p_fail(t):
                """计算在时间t未达标的概率"""
                if t < survival_func['time'].min(): 
                    return 1.0
                if t > survival_func['time'].max(): 
                    return 0.0
                return np.interp(t, survival_func['time'], survival_func['prob'])

            def total_risk(t, w=0.5):
                """
                总风险函数
                w: 检测失败风险权重
                1-w: 临床风险权重
                """
                test_fail_risk = p_fail(t)  # 检测失败风险
                clinical_risk = self.calculate_risk_weight(t)  # 临床风险
                return w * test_fail_risk + (1 - w) * clinical_risk

            # 寻找最小化总风险的时间点
            # 搜索范围基于实际数据
            min_time = max(10, group_data['Time'].min())
            max_time = min(30, group_data['Time'].max() + 5)
            
            res = minimize_scalar(total_risk, bounds=(min_time, max_time), method='bounded')
            
            self.results[i] = {
                'bmi_range': (group_data['BMI'].min(), group_data['BMI'].max()),
                'time_range': (group_data['Time'].min(), group_data['Time'].max()),
                'sample_size': len(group_data),
                'optimal_time': res.x,
                'min_risk': res.fun,
                'survival_model': kmf
            }

        plt.title('各BMI组的Kaplan-Meier生存曲线')
        plt.xlabel('孕周')
        plt.ylabel('Y染色体浓度<4%的概率 (生存概率)')
        plt.legend()
        plt.grid(True)
        plt.savefig('survival_curves_by_group.png', dpi=300, bbox_inches='tight')
        plt.show()

        # 打印结果
        print("\n--- 各组最佳NIPT时点 ---")
        for i, res in self.results.items():
            print(
                f"组 {i} (BMI: {res['bmi_range'][0]:.1f}-{res['bmi_range'][1]:.1f}, "
                f"样本数: {res['sample_size']}):\n"
                f"  >>> 最佳NIPT时点: {res['optimal_time']:.2f}周\n"
                f"  >>> 最小风险值: {res['min_risk']:.4f}\n"
            )

    def analyze_measurement_error(self, error_std_dev=0.002, n_simulations=100):
        """
        分析测量误差的影响
        """
        print(f"\n步骤5: 分析测量误差影响 (标准差 = {error_std_dev})...")
        
        simulated_times = {i: [] for i in range(self.k)}

        for n in range(n_simulations):
            if (n + 1) % 20 == 0:
                print(f"  运行模拟 {n+1}/{n_simulations}...")
            
            # 创建带噪声的数据
            noisy_df = self.raw_df.copy()
            noise = np.random.normal(0, error_std_dev, len(noisy_df))
            noisy_df['Y_Concentration'] += noise

            # 重新计算达标时间
            achieved_noisy = noisy_df[noisy_df['Y_Concentration'] >= self.threshold]
            first_event_noisy = achieved_noisy.loc[achieved_noisy.groupby('ID')['Week'].idxmin()]
            
            event_df_noisy = self.event_df.copy().reset_index()
            event_df_noisy = event_df_noisy.merge(first_event_noisy[['ID', 'Week']], on='ID', how='left')
            
            event_df_noisy['Event'] = np.where(event_df_noisy['Week'].notna(), 1, 0)
            event_df_noisy['Time'] = event_df_noisy['Week'].fillna(
                self.raw_df.groupby('ID')['Week'].max()
            )
            
            event_df_noisy = event_df_noisy.dropna(subset=['Time', 'Event'])
            
            for i in range(self.k):
                group_data_noisy = event_df_noisy[event_df_noisy['Cluster'] == i]
                group_data_noisy = group_data_noisy.dropna(subset=['Time', 'Event'])
                
                if len(group_data_noisy) < 2 or len(group_data_noisy[group_data_noisy['Event']==1]) < 1:
                    continue

                kmf_noisy = KaplanMeierFitter()
                kmf_noisy.fit(group_data_noisy['Time'], event_observed=group_data_noisy['Event'])

                survival_func_noisy = kmf_noisy.survival_function_.reset_index()
                survival_func_noisy.columns = ['time', 'prob']
                
                def p_fail_noisy(t):
                    if t < survival_func_noisy['time'].min(): return 1.0
                    if t > survival_func_noisy['time'].max(): return 0.0
                    return np.interp(t, survival_func_noisy['time'], survival_func_noisy['prob'])

                def total_risk_noisy(t, w=0.5):
                    return w * p_fail_noisy(t) + (1 - w) * self.calculate_risk_weight(t)

                res_noisy = minimize_scalar(total_risk_noisy, bounds=(10, 25), method='bounded')
                simulated_times[i].append(res_noisy.x)

        # 可视化结果
        self._visualize_error_analysis(simulated_times, error_std_dev)

        # 打印误差分析结果
        print("\n--- 误差分析总结 ---")
        for i in range(self.k):
            times = simulated_times[i]
            if not times:
                print(f"组 {i}: 数据不足，无法进行稳定模拟")
                continue
            original_time = self.results[i]['optimal_time']
            mean_time = np.mean(times)
            std_time = np.std(times)
            print(
                f"组 {i}:\n"
                f"  原始最佳时点: {original_time:.2f}周\n"
                f"  含误差平均时点: {mean_time:.2f}周 (标准差: {std_time:.2f})\n"
                f"  时点变化: {abs(mean_time - original_time):.2f}周"
            )

    def _visualize_error_analysis(self, simulated_times, error_std_dev):
        """
        可视化误差分析结果
        """
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        # 箱线图
        data_for_box = []
        labels = []
        for i in range(self.k):
            if simulated_times[i]:
                data_for_box.append(simulated_times[i])
                labels.append(f'组 {i}')
        
        if data_for_box:
            axes[0].boxplot(data_for_box, labels=labels)
            axes[0].set_title(f'测量误差影响 (标准差={error_std_dev})')
            axes[0].set_ylabel('最佳时点 (周)')
            axes[0].set_xlabel('BMI分组')
            axes[0].grid(True, linestyle='--', alpha=0.6)
        
        # 原始vs模拟时点比较
        original_times = [self.results[i]['optimal_time'] for i in range(self.k) if simulated_times[i]]
        mean_simulated = [np.mean(simulated_times[i]) for i in range(self.k) if simulated_times[i]]
        
        if original_times and mean_simulated:
            x_pos = np.arange(len(original_times))
            width = 0.35
            
            axes[1].bar(x_pos - width/2, original_times, width, label='原始时点', alpha=0.7)
            axes[1].bar(x_pos + width/2, mean_simulated, width, label='含误差时点', alpha=0.7)
            
            axes[1].set_xlabel('BMI分组')
            axes[1].set_ylabel('最佳时点 (周)')
            axes[1].set_title('原始时点 vs 含误差时点比较')
            axes[1].set_xticks(x_pos)
            axes[1].set_xticklabels([f'组 {i}' for i in range(self.k) if simulated_times[i]])
            axes[1].legend()
            axes[1].grid(True, linestyle='--', alpha=0.6)
        
        plt.tight_layout()
        plt.savefig('error_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()

    def comprehensive_analysis(self):
        """
        执行综合分析
        """
        print("开始执行综合分析...")
        
        # 数据预处理
        if not self.preprocess_data():
            return
        
        # 预测未达标孕妇
        self.predict_missing_times()
        
        # 确定最佳K值
        self.find_optimal_k()
        
        # 执行聚类
        self.perform_clustering()
        
        # 分析各组并计算最佳时点
        self.analyze_groups_and_find_optimal_times()
        
        # 分析测量误差影响
        self.analyze_measurement_error(error_std_dev=0.002, n_simulations=100)
        
        print("\n分析完成！所有图片已保存到当前文件夹。")

# 主程序
if __name__ == '__main__':
    # 确保Excel文件路径正确
    excel_file = '孕周 BMI Y染色体 全.xlsx'
    
    solver = NIPTProblem2Solver(excel_file)
    solver.comprehensive_analysis()
