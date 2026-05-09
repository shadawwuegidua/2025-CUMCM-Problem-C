import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from scipy import stats
from scipy.interpolate import interp1d
from scipy.optimize import minimize_scalar
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

class NIPTClusteringAnalysis:
    def __init__(self, excel_file):
        """
        NIPT聚类分析类
        
        参数:
        excel_file: Excel文件路径
        """
        self.df = pd.read_excel(excel_file)
        self.df_male = None
        self.data_for_clustering = None
        self.clustering_results = {}
        
    def load_and_preprocess_data(self):
        """
        数据加载和预处理
        """
        print("正在加载和预处理数据...")
        
        # 筛选男胎孕妇
        self.df_male = self.df.dropna(subset=['Y染色体浓度'])
        print(f"男胎孕妇数据量: {len(self.df_male)}")
        
        # 按孕妇代码分组，计算每个孕妇的达标时间
        grouped = self.df_male.groupby('孕妇代码')
        达标时间_dict = {}
        
        for code, group in grouped:
            group_sorted = group.sort_values('检测孕周')
            # 找到首次Y染色体浓度≥0.04的行
            达标_row = group_sorted[group_sorted['Y染色体浓度'] >= 0.04]
            if not 达标_row.empty:
                达标时间_dict[code] = 达标_row.iloc[0]['检测孕周']
            else:
                达标时间_dict[code] = None
        
        # 过滤出有达标时间的孕妇
        valid_codes = [code for code, time in 达标时间_dict.items() if time is not None]
        print(f"已达标孕妇数量: {len(valid_codes)}")
        
        # 计算每个孕妇的BMI均值
        bmi_dict = {}
        for code in valid_codes:
            bmi_mean = self.df_male[self.df_male['孕妇代码'] == code]['孕妇BMI'].mean()
            bmi_dict[code] = bmi_mean
        
        # 构建聚类数据集
        self.data_for_clustering = pd.DataFrame({
            '孕妇代码': list(bmi_dict.keys()),
            'BMI': list(bmi_dict.values()),
            '达标时间': [达标时间_dict[code] for code in bmi_dict.keys()]
        })
        
        print("数据预处理完成")
        return self.data_for_clustering
    
    def linear_interpolation_prediction(self, code, target_concentration=0.04):
        """
        使用线性插值法预测孕妇的达标时间
        
        参数:
        code: 孕妇代码
        target_concentration: 目标浓度阈值
        
        返回:
        预测的达标时间，如果无法预测则返回None
        """
        # 获取该孕妇的所有检测数据
        woman_data = self.df_male[self.df_male['孕妇代码'] == code].sort_values('检测孕周')
        
        if len(woman_data) < 2:
            return None
        
        weeks = woman_data['检测孕周'].values
        concentrations = woman_data['Y染色体浓度'].values
        
        # 检查是否已经达标
        if max(concentrations) >= target_concentration:
            return weeks[concentrations >= target_concentration][0]
        
        # 检查是否有上升趋势
        if concentrations[-1] <= concentrations[0]:
            return None
        
        # 使用线性插值预测
        try:
            f = interp1d(concentrations, weeks, kind='linear', bounds_error=False, fill_value='extrapolate')
            predicted_week = f(target_concentration)
            
            # 确保预测时间在合理范围内
            if predicted_week > max(weeks) and predicted_week < 30:  # 假设30周为最大合理孕周
                return predicted_week
        except:
            pass
        
        return None
    
    def lmm_prediction(self, code, target_concentration=0.04):
        """
        使用LMM模型预测孕妇的达标时间
        
        基于图片中提供的模型:
        Y_ij = 0.082 + 0.011 × 孕周数_std_ij - 0.003 × BMI_std_ij + u_i + ε_ij
        
        参数:
        code: 孕妇代码
        target_concentration: 目标浓度阈值
        
        返回:
        预测的达标时间
        """
        # 获取该孕妇的数据
        woman_data = self.df_male[self.df_male['孕妇代码'] == code].sort_values('检测孕周')
        
        if len(woman_data) < 1:
            return None
        
        # 标准化孕周数和BMI
        weeks = woman_data['检测孕周'].values
        bmi = woman_data['孕妇BMI'].iloc[0]  # 使用第一个BMI值
        
        # 标准化（这里使用简单的z-score标准化）
        weeks_std = (weeks - np.mean(weeks)) / np.std(weeks) if np.std(weeks) > 0 else weeks
        bmi_std = (bmi - self.data_for_clustering['BMI'].mean()) / self.data_for_clustering['BMI'].std()
        
        # LMM模型参数
        beta0 = 0.082
        beta1 = 0.011
        beta2 = -0.003
        
        # 预测函数
        def predict_concentration(week_std):
            return beta0 + beta1 * week_std + beta2 * bmi_std
        
        # 寻找达到目标浓度的孕周
        def objective(week_std):
            predicted_conc = predict_concentration(week_std)
            return (predicted_conc - target_concentration) ** 2
        
        try:
            # 在合理范围内寻找最优解
            result = minimize_scalar(objective, bounds=(min(weeks_std), max(weeks_std) + 5), method='bounded')
            
            if result.success:
                predicted_week_std = result.x
                # 反标准化
                predicted_week = predicted_week_std * np.std(weeks) + np.mean(weeks)
                
                # 确保预测时间合理
                if predicted_week > max(weeks) and predicted_week < 30:
                    return predicted_week
        except:
            pass
        
        return None
    
    def survival_analysis_prediction(self, code, target_concentration=0.04):
        """
        使用生存分析方法预测达标时间
        
        原理: 将达标时间视为"生存时间"，未达标视为"删失"
        使用Kaplan-Meier估计器或Cox比例风险模型
        
        参数:
        code: 孕妇代码
        target_concentration: 目标浓度阈值
        
        返回:
        预测的达标时间
        """
        # 获取该孕妇的数据
        woman_data = self.df_male[self.df_male['孕妇代码'] == code].sort_values('检测孕周')
        
        if len(woman_data) < 2:
            return None
        
        weeks = woman_data['检测孕周'].values
        concentrations = woman_data['Y染色体浓度'].values
        
        # 检查是否已经达标
        if max(concentrations) >= target_concentration:
            return weeks[concentrations >= target_concentration][0]
        
        # 使用简单的线性外推进行生存分析
        # 计算浓度增长率
        concentration_changes = np.diff(concentrations)
        week_changes = np.diff(weeks)
        
        if len(concentration_changes) > 0 and np.mean(week_changes) > 0:
            growth_rate = np.mean(concentration_changes) / np.mean(week_changes)
            
            if growth_rate > 0:  # 只有正增长才进行预测
                current_week = weeks[-1]
                current_conc = concentrations[-1]
                
                # 预测达到目标浓度需要的时间
                time_to_target = (target_concentration - current_conc) / growth_rate
                predicted_week = current_week + time_to_target
                
                # 确保预测时间合理
                if predicted_week > current_week and predicted_week < 30:
                    return predicted_week
        
        return None
    
    def predict_missing_times(self):
        """
        为未达标的孕妇预测达标时间
        """
        print("正在为未达标孕妇预测达标时间...")
        
        # 获取所有男胎孕妇代码
        all_male_codes = self.df_male['孕妇代码'].unique()
        current_codes = set(self.data_for_clustering['孕妇代码'])
        missing_codes = set(all_male_codes) - current_codes
        
        print(f"未达标孕妇数量: {len(missing_codes)}")
        
        predicted_times = {}
        methods = ['linear', 'lmm', 'survival']
        
        for code in missing_codes:
            predictions = {}
            
            # 线性插值法
            pred_linear = self.linear_interpolation_prediction(code)
            if pred_linear:
                predictions['linear'] = pred_linear
            
            # LMM模型
            pred_lmm = self.lmm_prediction(code)
            if pred_lmm:
                predictions['lmm'] = pred_lmm
            
            # 生存分析
            pred_survival = self.survival_analysis_prediction(code)
            if pred_survival:
                predictions['survival'] = pred_survival
            
            if predictions:
                # 使用多种方法的平均值
                predicted_times[code] = np.mean(list(predictions.values()))
                print(f"孕妇 {code}: 预测达标时间 {predicted_times[code]:.2f}周 (方法: {list(predictions.keys())})")
        
        # 将预测结果添加到数据中
        if predicted_times:
            predicted_df = pd.DataFrame({
                '孕妇代码': list(predicted_times.keys()),
                'BMI': [self.df_male[self.df_male['孕妇代码'] == code]['孕妇BMI'].mean() 
                        for code in predicted_times.keys()],
                '达标时间': list(predicted_times.values()),
                '预测方法': 'multiple'
            })
            
            # 合并到原数据
            self.data_for_clustering = pd.concat([self.data_for_clustering, predicted_df], ignore_index=True)
            print(f"成功预测 {len(predicted_times)} 个未达标孕妇的达标时间")
        
        return self.data_for_clustering
    
    def automatic_k_selection(self, max_k=10):
        """
        自动选择最佳K值
        
        使用多种方法:
        1. 肘部法 (Elbow Method)
        2. 轮廓系数法 (Silhouette Score)
        3. 卡林斯基-哈拉巴斯指数 (Calinski-Harabasz Index)
        
        参数:
        max_k: 最大K值
        
        返回:
        最佳K值
        """
        print("正在自动选择最佳K值...")
        
        X = self.data_for_clustering[['BMI', '达标时间']].values
        
        # 标准化数据
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # 计算不同K值的指标
        k_range = range(2, max_k + 1)
        sse = []
        silhouette_scores = []
        calinski_scores = []
        
        for k in k_range:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            cluster_labels = kmeans.fit_predict(X_scaled)
            
            # SSE (Sum of Squared Errors)
            sse.append(kmeans.inertia_)
            
            # 轮廓系数
            silhouette_scores.append(silhouette_score(X_scaled, cluster_labels))
            
            # 卡林斯基-哈拉巴斯指数
            from sklearn.metrics import calinski_harabasz_score
            calinski_scores.append(calinski_harabasz_score(X_scaled, cluster_labels))
        
        # 肘部法 - 寻找拐点
        def find_elbow(sse_values):
            """寻找肘部拐点"""
            # 计算二阶导数
            second_derivative = np.diff(sse_values, 2)
            # 找到二阶导数最大的点（拐点）
            elbow_idx = np.argmax(second_derivative) + 2  # +2因为二阶导数比原数组少2个元素
            return k_range[elbow_idx]
        
        elbow_k = find_elbow(sse)
        
        # 轮廓系数法 - 选择最高分
        silhouette_k = k_range[np.argmax(silhouette_scores)]
        
        # 卡林斯基-哈拉巴斯指数 - 选择最高分
        calinski_k = k_range[np.argmax(calinski_scores)]
        
        # 综合选择（多数投票）
        k_candidates = [elbow_k, silhouette_k, calinski_k]
        best_k = max(set(k_candidates), key=k_candidates.count)
        
        print(f"肘部法推荐K值: {elbow_k}")
        print(f"轮廓系数法推荐K值: {silhouette_k}")
        print(f"卡林斯基-哈拉巴斯指数推荐K值: {calinski_k}")
        print(f"综合选择最佳K值: {best_k}")
        
        # 绘制选择过程图
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # 肘部图
        axes[0, 0].plot(k_range, sse, 'bo-')
        axes[0, 0].axvline(x=elbow_k, color='r', linestyle='--', label=f'肘部点 K={elbow_k}')
        axes[0, 0].set_xlabel('K值')
        axes[0, 0].set_ylabel('SSE')
        axes[0, 0].set_title('肘部法')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # 轮廓系数图
        axes[0, 1].plot(k_range, silhouette_scores, 'go-')
        axes[0, 1].axvline(x=silhouette_k, color='r', linestyle='--', label=f'最佳K={silhouette_k}')
        axes[0, 1].set_xlabel('K值')
        axes[0, 1].set_ylabel('轮廓系数')
        axes[0, 1].set_title('轮廓系数法')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # 卡林斯基-哈拉巴斯指数图
        axes[1, 0].plot(k_range, calinski_scores, 'mo-')
        axes[1, 0].axvline(x=calinski_k, color='r', linestyle='--', label=f'最佳K={calinski_k}')
        axes[1, 0].set_xlabel('K值')
        axes[1, 0].set_ylabel('卡林斯基-哈拉巴斯指数')
        axes[1, 0].set_title('卡林斯基-哈拉巴斯指数法')
        axes[1, 0].legend()
        axes[1, 0].grid(True)
        
        # 综合比较图
        axes[1, 1].plot(k_range, sse, 'bo-', label='SSE', alpha=0.7)
        ax2 = axes[1, 1].twinx()
        ax2.plot(k_range, silhouette_scores, 'go-', label='轮廓系数', alpha=0.7)
        ax2.plot(k_range, calinski_scores, 'mo-', label='卡林斯基-哈拉巴斯指数', alpha=0.7)
        axes[1, 1].axvline(x=best_k, color='r', linestyle='--', label=f'最终选择K={best_k}')
        axes[1, 1].set_xlabel('K值')
        axes[1, 1].set_ylabel('SSE')
        ax2.set_ylabel('其他指标')
        axes[1, 1].set_title('综合比较')
        axes[1, 1].legend(loc='upper left')
        ax2.legend(loc='upper right')
        axes[1, 1].grid(True)
        
        plt.tight_layout()
        plt.show()
        
        return best_k, scaler
    
    def calculate_anova_statistics(self, X, cluster_labels, k):
        """
        计算ANOVA统计量
        
        参数:
        X: 数据矩阵
        cluster_labels: 聚类标签
        k: 聚类数
        
        返回:
        包含各种统计量的字典
        """
        n = len(X)
        n_features = X.shape[1]
        
        # 计算总体均值
        grand_mean = np.mean(X, axis=0)
        
        # 计算SST (Total Sum of Squares)
        SST = np.sum((X - grand_mean) ** 2)
        
        # 计算SSB (Between-group Sum of Squares)
        SSB = 0
        for cluster_id in range(k):
            cluster_mask = cluster_labels == cluster_id
            cluster_data = X[cluster_mask]
            if len(cluster_data) > 0:
                cluster_mean = np.mean(cluster_data, axis=0)
                cluster_size = len(cluster_data)
                SSB += cluster_size * np.sum((cluster_mean - grand_mean) ** 2)
        
        # 计算SSE (Within-group Sum of Squares)
        SSE = SST - SSB
        
        # 计算自由度
        df_between = k - 1  # 组间自由度
        df_within = n - k   # 组内自由度
        df_total = n - 1    # 总自由度
        
        # 计算均方
        MSB = SSB / df_between if df_between > 0 else 0  # 组间均方
        MSE = SSE / df_within if df_within > 0 else 0    # 组内均方
        
        # 计算F统计量
        F_statistic = MSB / MSE if MSE > 0 else 0
        
        # 计算p值
        p_value = 1 - stats.f.cdf(F_statistic, df_between, df_within) if MSE > 0 else 1
        
        # 计算R²
        R_squared = SSB / SST if SST > 0 else 0
        
        return {
            'SST': SST,
            'SSB': SSB,
            'SSE': SSE,
            'df_between': df_between,
            'df_within': df_within,
            'df_total': df_total,
            'MSB': MSB,
            'MSE': MSE,
            'F_statistic': F_statistic,
            'p_value': p_value,
            'R_squared': R_squared
        }
    
    def perform_clustering_analysis(self, k_values=None):
        """
        执行完整的聚类分析
        
        参数:
        k_values: 要测试的K值列表，如果为None则自动选择
        """
        print("开始执行聚类分析...")
        
        # 数据预处理
        self.load_and_preprocess_data()
        
        # 预测未达标孕妇的达标时间
        self.predict_missing_times()
        
        # 自动选择K值
        if k_values is None:
            best_k, scaler = self.automatic_k_selection()
            k_values = [best_k]
        else:
            # 标准化数据
            from sklearn.preprocessing import StandardScaler
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(self.data_for_clustering[['BMI', '达标时间']].values)
        
        # 对每个K值进行分析
        for k in k_values:
            print(f"\n=== 分析K={k}的聚类结果 ===")
            
            # 执行聚类
            X = self.data_for_clustering[['BMI', '达标时间']].values
            X_scaled = scaler.fit_transform(X)
            
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            cluster_labels = kmeans.fit_predict(X_scaled)
            
            # 添加聚类标签到数据
            analysis_data = self.data_for_clustering.copy()
            analysis_data['cluster'] = cluster_labels
            
            # 计算ANOVA统计量
            anova_stats = self.calculate_anova_statistics(X_scaled, cluster_labels, k)
            
            print(f"ANOVA统计量 (K={k}):")
            print(f"  SST (总平方和): {anova_stats['SST']:.4f}")
            print(f"  SSB (组间平方和): {anova_stats['SSB']:.4f}")
            print(f"  SSE (组内平方和): {anova_stats['SSE']:.4f}")
            print(f"  组间自由度: {anova_stats['df_between']}")
            print(f"  组内自由度: {anova_stats['df_within']}")
            print(f"  组间均方 (MSB): {anova_stats['MSB']:.4f}")
            print(f"  组内均方 (MSE): {anova_stats['MSE']:.4f}")
            print(f"  F统计量: {anova_stats['F_statistic']:.4f}")
            print(f"  p值: {anova_stats['p_value']:.4f}")
            print(f"  R²: {anova_stats['R_squared']:.4f}")
            
            # 分析每个聚类组
            cluster_groups = analysis_data.groupby('cluster')
            result = []
            
            for cluster, group in cluster_groups:
                bmi_min = group['BMI'].min()
                bmi_max = group['BMI'].max()
                time_min = group['达标时间'].min()
                time_max = group['达标时间'].max()
                time_mean = group['达标时间'].mean()
                time_25 = group['达标时间'].quantile(0.25)
                time_75 = group['达标时间'].quantile(0.75)
                
                result.append({
                    '聚类组': cluster,
                    '样本数': len(group),
                    'BMI区间': f'[{bmi_min:.2f}, {bmi_max:.2f}]',
                    '达标时间范围': f'[{time_min:.2f}, {time_max:.2f}]',
                    '平均达标时间': f'{time_mean:.2f}',
                    '25%分位数': f'{time_25:.2f}',
                    '75%分位数': f'{time_75:.2f}',
                    '最保守时点': f'{time_min:.2f}'
                })
            
            result_df = pd.DataFrame(result)
            print(f"\nK={k}聚类结果:")
            print(result_df)
            
            # 可视化聚类结果
            self.visualize_clustering_results(analysis_data, k, anova_stats)
            
            # 保存结果
            self.clustering_results[k] = {
                'data': analysis_data,
                'anova_stats': anova_stats,
                'result_summary': result_df
            }
    
    def visualize_clustering_results(self, data, k, anova_stats):
        """
        可视化聚类结果
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. BMI vs 达标时间散点图
        colors = plt.cm.Set3(np.linspace(0, 1, k))
        for cluster_id in range(k):
            cluster_data = data[data['cluster'] == cluster_id]
            axes[0, 0].scatter(cluster_data['BMI'], cluster_data['达标时间'], 
                             c=[colors[cluster_id]], label=f'聚类组 {cluster_id}', alpha=0.7)
        
        axes[0, 0].set_xlabel('BMI')
        axes[0, 0].set_ylabel('达标时间 (周)')
        axes[0, 0].set_title(f'K={k} 聚类结果 (BMI vs 达标时间)')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. 聚类中心
        cluster_centers = data.groupby('cluster')[['BMI', '达标时间']].mean()
        axes[0, 1].scatter(cluster_centers['BMI'], cluster_centers['达标时间'], 
                          c='red', s=200, marker='x', label='聚类中心')
        
        for i, (_, center) in enumerate(cluster_centers.iterrows()):
            axes[0, 1].annotate(f'中心{i}', (center['BMI'], center['达标时间']), 
                               xytext=(5, 5), textcoords='offset points')
        
        axes[0, 1].set_xlabel('BMI')
        axes[0, 1].set_ylabel('达标时间 (周)')
        axes[0, 1].set_title('聚类中心')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. 各聚类组的达标时间分布
        cluster_times = [data[data['cluster'] == i]['达标时间'].values for i in range(k)]
        axes[1, 0].boxplot(cluster_times, labels=[f'组{i}' for i in range(k)])
        axes[1, 0].set_ylabel('达标时间 (周)')
        axes[1, 0].set_title('各聚类组达标时间分布')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 4. 统计量总结
        stats_text = f"""ANOVA统计量总结 (K={k}):
        
SST = {anova_stats['SST']:.4f}
SSB = {anova_stats['SSB']:.4f}
SSE = {anova_stats['SSE']:.4f}

F统计量 = {anova_stats['F_statistic']:.4f}
p值 = {anova_stats['p_value']:.4f}
R² = {anova_stats['R_squared']:.4f}

组间自由度 = {anova_stats['df_between']}
组内自由度 = {anova_stats['df_within']}"""
        
        axes[1, 1].text(0.1, 0.5, stats_text, transform=axes[1, 1].transAxes, 
                        fontsize=10, verticalalignment='center',
                        bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.5))
        axes[1, 1].set_xlim(0, 1)
        axes[1, 1].set_ylim(0, 1)
        axes[1, 1].axis('off')
        axes[1, 1].set_title('统计量总结')
        
        plt.tight_layout()
        plt.show()

# 使用示例
if __name__ == "__main__":
    # 创建分析实例
    analyzer = NIPTClusteringAnalysis('孕周 BMI Y染色体 全.xlsx')
    
    # 执行完整分析
    analyzer.perform_clustering_analysis()
    
    # 如果需要测试特定的K值
    # analyzer.perform_clustering_analysis(k_values=[2, 3, 4, 5])
