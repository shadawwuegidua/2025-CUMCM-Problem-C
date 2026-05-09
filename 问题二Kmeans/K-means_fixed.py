import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from scipy import stats
from scipy.interpolate import interp1d
from scipy.optimize import minimize_scalar
import warnings
warnings.filterwarnings('ignore')

# 生存分析相关导入
try:
    from lifelines import KaplanMeierFitter, CoxPHFitter, WeibullAFTFitter
    from lifelines.statistics import logrank_test
    from lifelines.utils import concordance_index
    LIFELINES_AVAILABLE = True
except ImportError:
    print("警告: lifelines库未安装，生存分析功能将不可用")
    LIFELINES_AVAILABLE = False

# 设置中文字体
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

class NIPTComprehensiveAnalysis:
    def __init__(self, excel_file):
        """
        综合NIPT分析类，整合K-means聚类、LMM模型和生存分析
        
        参数:
        excel_file: Excel文件路径
        """
        self.df = pd.read_excel(excel_file)
        self.df_male = None
        self.data_for_clustering = None
        self.survival_data = None
        self.clustering_results = {}
        self.prediction_comparison = {}
        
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
        
        # 构建生存分析数据集
        self._build_survival_data()
        
        print("数据预处理完成")
        return self.data_for_clustering
    
    def _build_survival_data(self):
        """
        构建生存分析数据集
        """
        survival_data_list = []
        grouped = self.df_male.groupby('孕妇代码')
        
        for code, group in grouped:
            group_sorted = group.sort_values('检测孕周')
            
            # 找到首次Y染色体浓度≥0.04的行
            达标_row = group_sorted[group_sorted['Y染色体浓度'] >= 0.04]
            
            if not 达标_row.empty:
                # 事件发生
                达标_time = 达标_row.iloc[0]['检测孕周']
                event = 1  # 事件发生
            else:
                # 删失（在观察期结束时未达标）
                达标_time = group_sorted['检测孕周'].max()
                event = 0  # 删失
            
            # 获取该孕妇的BMI均值和其他协变量
            bmi_mean = group_sorted['孕妇BMI'].mean()
            age = group_sorted.iloc[0].get('孕妇年龄', 30)  # 默认年龄30
            ivf = group_sorted.iloc[0].get('IVF妊娠方式', 0)
            pregnancy_count = group_sorted.iloc[0].get('孕妇的怀孕次数', 1)
            
            survival_data_list.append({
                '孕妇代码': code,
                'BMI': bmi_mean,
                '年龄': age,
                'IVF': ivf,
                '怀孕次数': pregnancy_count,
                '时间': 达标_time,
                '事件': event
            })
        
        self.survival_data = pd.DataFrame(survival_data_list)
        print(f"生存分析数据量: {len(self.survival_data)}")
        print(f"事件发生数: {self.survival_data['事件'].sum()}")
        print(f"删失数: {len(self.survival_data) - self.survival_data['事件'].sum()}")
    
    def calculate_risk_weight(self, week):
        """
        根据孕周计算风险权重（线性趋势）
        小于12周风险权重为0，大于28周风险权重为1，中间线性插值
        
        参数:
        week: 孕周
        
        返回:
        风险权重（0-1之间，值越大风险越高）
        """
        if week < 12:
            return 0.0
        elif week > 28:
            return 1.0
        else:
            # 线性插值：12周时为0，28周时为1
            return (week - 12) / (28 - 12)
    
    def linear_interpolation_prediction(self, code, target_concentration=0.04):
        """
        使用线性插值法预测孕妇的达标时间
        """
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
            
            if predicted_week > max(weeks) and predicted_week < 30:
                return float(predicted_week)  # 确保返回float类型
        except Exception as e:
            print(f"线性插值预测失败 {code}: {e}")
        
        return None
    
    def lmm_prediction(self, code, target_concentration=0.04):
        """
        使用LMM模型预测孕妇的达标时间
        """
        woman_data = self.df_male[self.df_male['孕妇代码'] == code].sort_values('检测孕周')
        
        if len(woman_data) < 1:
            return None
        
        weeks = woman_data['检测孕周'].values
        bmi = woman_data['孕妇BMI'].iloc[0]
        
        # 标准化
        weeks_std = (weeks - np.mean(weeks)) / np.std(weeks) if np.std(weeks) > 0 else weeks
        bmi_std = (bmi - self.data_for_clustering['BMI'].mean()) / self.data_for_clustering['BMI'].std()
        
        # LMM模型参数
        beta0, beta1, beta2 = 0.082, 0.011, -0.003
        
        def predict_concentration(week_std):
            return beta0 + beta1 * week_std + beta2 * bmi_std
        
        def objective(week_std):
            predicted_conc = predict_concentration(week_std)
            return (predicted_conc - target_concentration) ** 2
        
        try:
            result = minimize_scalar(objective, bounds=(min(weeks_std), max(weeks_std) + 5), method='bounded')
            
            if result.success:
                predicted_week_std = result.x
                predicted_week = predicted_week_std * np.std(weeks) + np.mean(weeks)
                
                if predicted_week > max(weeks) and predicted_week < 30:
                    return float(predicted_week)  # 确保返回float类型
        except Exception as e:
            print(f"LMM预测失败 {code}: {e}")
        
        return None
    
    def survival_analysis_prediction(self, code, target_concentration=0.04):
        """
        使用生存分析方法预测达标时间
        """
        woman_data = self.df_male[self.df_male['孕妇代码'] == code].sort_values('检测孕周')
        
        if len(woman_data) < 2:
            return None
        
        weeks = woman_data['检测孕周'].values
        concentrations = woman_data['Y染色体浓度'].values
        
        # 检查是否已经达标
        if max(concentrations) >= target_concentration:
            return float(weeks[concentrations >= target_concentration][0])
        
        # 使用简单的线性外推进行生存分析
        concentration_changes = np.diff(concentrations)
        week_changes = np.diff(weeks)
        
        if len(concentration_changes) > 0 and np.mean(week_changes) > 0:
            growth_rate = np.mean(concentration_changes) / np.mean(week_changes)
            
            if growth_rate > 0:
                current_week = weeks[-1]
                current_conc = concentrations[-1]
                
                time_to_target = (target_concentration - current_conc) / growth_rate
                predicted_week = current_week + time_to_target
                
                if predicted_week > current_week and predicted_week < 30:
                    return float(predicted_week)  # 确保返回float类型
        
        return None
    
    def predict_missing_times(self):
        """
        为未达标的孕妇预测达标时间，并比较不同方法
        """
        print("正在为未达标孕妇预测达标时间...")
        
        # 获取所有男胎孕妇代码
        all_male_codes = self.df_male['孕妇代码'].unique()
        current_codes = set(self.data_for_clustering['孕妇代码'])
        missing_codes = set(all_male_codes) - current_codes
        
        print(f"未达标孕妇数量: {len(missing_codes)}")
        
        prediction_results = {}
        
        for code in missing_codes:
            print(f"正在预测孕妇 {code}...")
            predictions = {}
            
            # 线性插值法
            pred_linear = self.linear_interpolation_prediction(code)
            if pred_linear is not None:
                predictions['linear'] = pred_linear
                print(f"  Linear预测: {pred_linear:.2f}周")
            
            # LMM模型
            pred_lmm = self.lmm_prediction(code)
            if pred_lmm is not None:
                predictions['lmm'] = pred_lmm
                print(f"  LMM预测: {pred_lmm:.2f}周")
            
            # 生存分析
            pred_survival = self.survival_analysis_prediction(code)
            if pred_survival is not None:
                predictions['survival'] = pred_survival
                print(f"  Survival预测: {pred_survival:.2f}周")
            
            if predictions:
                prediction_results[code] = predictions
                print(f"孕妇 {code} 预测完成: {predictions}")
            else:
                print(f"孕妇 {code} 所有方法预测失败")
        
        # 比较不同预测方法
        self._compare_prediction_methods(prediction_results)
        
        # 使用多种方法的平均值
        predicted_times = {}
        for code, predictions in prediction_results.items():
            predicted_times[code] = np.mean(list(predictions.values()))
        
        # 将预测结果添加到数据中
        if predicted_times:
            predicted_df = pd.DataFrame({
                '孕妇代码': list(predicted_times.keys()),
                'BMI': [self.df_male[self.df_male['孕妇代码'] == code]['孕妇BMI'].mean() 
                        for code in predicted_times.keys()],
                '达标时间': list(predicted_times.values()),
                '预测方法': 'multiple'
            })
            
            self.data_for_clustering = pd.concat([self.data_for_clustering, predicted_df], ignore_index=True)
            print(f"成功预测 {len(predicted_times)} 个未达标孕妇的达标时间")
        
        return self.data_for_clustering, prediction_results
    
    def _compare_prediction_methods(self, prediction_results):
        """
        比较不同预测方法的差异
        """
        print("\n=== 预测方法比较分析 ===")
        
        if not prediction_results:
            print("没有预测结果可供比较")
            return
        
        # 提取各方法的预测值
        linear_preds = []
        lmm_preds = []
        survival_preds = []
        
        for code, predictions in prediction_results.items():
            if 'linear' in predictions:
                linear_preds.append(predictions['linear'])
            if 'lmm' in predictions:
                lmm_preds.append(predictions['lmm'])
            if 'survival' in predictions:
                survival_preds.append(predictions['survival'])
        
        # 计算统计量
        methods_data = {
            'Linear': linear_preds,
            'LMM': lmm_preds,
            'Survival': survival_preds
        }
        
        comparison_stats = {}
        for method, preds in methods_data.items():
            if preds:
                comparison_stats[method] = {
                    'count': len(preds),
                    'mean': np.mean(preds),
                    'std': np.std(preds),
                    'min': np.min(preds),
                    'max': np.max(preds)
                }
        
        # 打印比较结果
        print("\n各方法预测统计:")
        for method, stats in comparison_stats.items():
            print(f"{method}: 样本数={stats['count']}, 均值={stats['mean']:.2f}, "
                  f"标准差={stats['std']:.2f}, 范围=[{stats['min']:.2f}, {stats['max']:.2f}]")
        
        # 计算方法间相关性
        if len(linear_preds) > 1 and len(lmm_preds) > 1:
            # 找到同时有linear和lmm预测的样本
            common_codes = []
            for code, predictions in prediction_results.items():
                if 'linear' in predictions and 'lmm' in predictions:
                    common_codes.append((predictions['linear'], predictions['lmm']))
            
            if len(common_codes) > 1:
                linear_common, lmm_common = zip(*common_codes)
                correlation = np.corrcoef(linear_common, lmm_common)[0, 1]
                print(f"\nLinear vs LMM 相关性: {correlation:.4f}")
        
        # 可视化比较
        self._visualize_prediction_comparison(prediction_results)
        
        return comparison_stats
    
    def _visualize_prediction_comparison(self, prediction_results):
        """
        可视化预测方法比较
        """
        if not prediction_results:
            return
        
        # 准备数据
        codes = list(prediction_results.keys())
        linear_preds = [prediction_results[code].get('linear', np.nan) for code in codes]
        lmm_preds = [prediction_results[code].get('lmm', np.nan) for code in codes]
        survival_preds = [prediction_results[code].get('survival', np.nan) for code in codes]
        
        # 创建比较图
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # 1. 各方法预测值分布
        methods = ['Linear', 'LMM', 'Survival']
        preds_data = [linear_preds, lmm_preds, survival_preds]
        
        # 过滤掉空数据
        valid_data = []
        valid_labels = []
        for method, data in zip(methods, preds_data):
            clean_data = [x for x in data if not np.isnan(x)]
            if clean_data:
                valid_data.append(clean_data)
                valid_labels.append(method)
        
        if valid_data:
            axes[0, 0].boxplot(valid_data, labels=valid_labels)
            axes[0, 0].set_title('各方法预测值分布')
            axes[0, 0].set_ylabel('预测达标时间 (周)')
            axes[0, 0].grid(True, alpha=0.3)
        else:
            axes[0, 0].text(0.5, 0.5, '无有效预测数据', ha='center', va='center', transform=axes[0, 0].transAxes)
            axes[0, 0].set_title('各方法预测值分布')
        
        # 2. Linear vs LMM 散点图
        valid_indices = ~(np.isnan(linear_preds) | np.isnan(lmm_preds))
        if np.any(valid_indices):
            axes[0, 1].scatter(np.array(linear_preds)[valid_indices], 
                              np.array(lmm_preds)[valid_indices], alpha=0.7)
            axes[0, 1].plot([10, 30], [10, 30], 'r--', alpha=0.5)  # 对角线
            axes[0, 1].set_xlabel('Linear预测')
            axes[0, 1].set_ylabel('LMM预测')
            axes[0, 1].set_title('Linear vs LMM 预测比较')
            axes[0, 1].grid(True, alpha=0.3)
        else:
            axes[0, 1].text(0.5, 0.5, '无Linear vs LMM数据', ha='center', va='center', transform=axes[0, 1].transAxes)
            axes[0, 1].set_title('Linear vs LMM 预测比较')
        
        # 3. 预测差异分析
        if len(linear_preds) > 1 and len(lmm_preds) > 1:
            common_codes = []
            for code, predictions in prediction_results.items():
                if 'linear' in predictions and 'lmm' in predictions:
                    common_codes.append(abs(predictions['linear'] - predictions['lmm']))
            
            if common_codes:
                axes[1, 0].hist(common_codes, bins=10, alpha=0.7, edgecolor='black')
                axes[1, 0].set_xlabel('预测差异 (周)')
                axes[1, 0].set_ylabel('频数')
                axes[1, 0].set_title('Linear vs LMM 预测差异分布')
                axes[1, 0].grid(True, alpha=0.3)
            else:
                axes[1, 0].text(0.5, 0.5, '无差异数据', ha='center', va='center', transform=axes[1, 0].transAxes)
                axes[1, 0].set_title('Linear vs LMM 预测差异分布')
        else:
            axes[1, 0].text(0.5, 0.5, '无差异数据', ha='center', va='center', transform=axes[1, 0].transAxes)
            axes[1, 0].set_title('Linear vs LMM 预测差异分布')
        
        # 4. 各方法预测值趋势
        x_pos = np.arange(len(codes))
        width = 0.25
        
        # 只绘制有数据的部分
        linear_values = [x if not np.isnan(x) else 0 for x in linear_preds]
        lmm_values = [x if not np.isnan(x) else 0 for x in lmm_preds]
        survival_values = [x if not np.isnan(x) else 0 for x in survival_preds]
        
        axes[1, 1].bar(x_pos - width, linear_values, width, label='Linear', alpha=0.7)
        axes[1, 1].bar(x_pos, lmm_values, width, label='LMM', alpha=0.7)
        axes[1, 1].bar(x_pos + width, survival_values, width, label='Survival', alpha=0.7)
        
        axes[1, 1].set_xlabel('孕妇代码')
        axes[1, 1].set_ylabel('预测达标时间 (周)')
        axes[1, 1].set_title('各孕妇的预测值比较')
        axes[1, 1].set_xticks(x_pos)
        axes[1, 1].set_xticklabels(codes, rotation=45)
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('prediction_methods_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def automatic_k_selection(self, max_k=10, use_elbow_only=False):
        """
        自动选择最佳K值
        
        参数:
        max_k: 最大K值
        use_elbow_only: 是否只使用肘部法（默认False，使用综合方法）
        """
        print("正在自动选择最佳K值...")
        
        X = self.data_for_clustering[['BMI', '达标时间']].values
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        k_range = range(2, max_k + 1)
        sse = []
        silhouette_scores = []
        calinski_scores = []
        
        for k in k_range:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            cluster_labels = kmeans.fit_predict(X_scaled)
            
            sse.append(kmeans.inertia_)
            silhouette_scores.append(silhouette_score(X_scaled, cluster_labels))
            
            from sklearn.metrics import calinski_harabasz_score
            calinski_scores.append(calinski_harabasz_score(X_scaled, cluster_labels))
        
        # 肘部法
        def find_elbow(sse_values):
            second_derivative = np.diff(sse_values, 2)
            elbow_idx = np.argmax(second_derivative) + 2
            return k_range[elbow_idx]
        
        elbow_k = find_elbow(sse)
        silhouette_k = k_range[np.argmax(silhouette_scores)]
        calinski_k = k_range[np.argmax(calinski_scores)]
        
        if use_elbow_only:
            best_k = elbow_k
            print("使用肘部法推荐K值")
        else:
            # 综合选择（多数投票）
            k_candidates = [elbow_k, silhouette_k, calinski_k]
            best_k = max(set(k_candidates), key=k_candidates.count)
            print("使用综合方法选择K值")
        
        print(f"肘部法推荐K值: {elbow_k}")
        print(f"轮廓系数法推荐K值: {silhouette_k}")
        print(f"卡林斯基-哈拉巴斯指数推荐K值: {calinski_k}")
        print(f"最终选择K值: {best_k}")
        
        # 绘制选择过程图
        self._plot_k_selection(k_range, sse, silhouette_scores, calinski_scores, 
                              elbow_k, silhouette_k, calinski_k, best_k)
        
        return best_k, scaler
    
    def _plot_k_selection(self, k_range, sse, silhouette_scores, calinski_scores, 
                         elbow_k, silhouette_k, calinski_k, best_k):
        """
        绘制K值选择过程图
        """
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
        plt.savefig('k_selection_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def calculate_anova_statistics(self, X, cluster_labels, k):
        """
        计算ANOVA统计量
        """
        n = len(X)
        grand_mean = np.mean(X, axis=0)
        
        SST = np.sum((X - grand_mean) ** 2)
        
        SSB = 0
        for cluster_id in range(k):
            cluster_mask = cluster_labels == cluster_id
            cluster_data = X[cluster_mask]
            if len(cluster_data) > 0:
                cluster_mean = np.mean(cluster_data, axis=0)
                cluster_size = len(cluster_data)
                SSB += cluster_size * np.sum((cluster_mean - grand_mean) ** 2)
        
        SSE = SST - SSB
        
        df_between = k - 1
        df_within = n - k
        df_total = n - 1
        
        MSB = SSB / df_between if df_between > 0 else 0
        MSE = SSE / df_within if df_within > 0 else 0
        
        F_statistic = MSB / MSE if MSE > 0 else 0
        p_value = 1 - stats.f.cdf(F_statistic, df_between, df_within) if MSE > 0 else 1
        R_squared = SSB / SST if SST > 0 else 0
        
        return {
            'SST': SST, 'SSB': SSB, 'SSE': SSE,
            'df_between': df_between, 'df_within': df_within, 'df_total': df_total,
            'MSB': MSB, 'MSE': MSE, 'F_statistic': F_statistic,
            'p_value': p_value, 'R_squared': R_squared
        }
    
    def perform_clustering_analysis(self, k_values=None, use_elbow_only=False):
        """
        执行完整的聚类分析
        
        参数:
        k_values: 要测试的K值列表，如果为None则自动选择
        use_elbow_only: 是否只使用肘部法选择K值
        """
        print("开始执行综合聚类分析...")
        
        # 数据预处理
        self.load_and_preprocess_data()
        
        # 预测未达标孕妇的达标时间
        self.data_for_clustering, prediction_results = self.predict_missing_times()
        
        # 自动选择K值
        if k_values is None:
            best_k, scaler = self.automatic_k_selection(use_elbow_only=use_elbow_only)
            k_values = [best_k]
        else:
            scaler = StandardScaler()
        
        # 对每个K值进行分析
        for k in k_values:
            print(f"\n=== 分析K={k}的聚类结果 ===")
            
            X = self.data_for_clustering[['BMI', '达标时间']].values
            X_scaled = scaler.fit_transform(X)
            
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            cluster_labels = kmeans.fit_predict(X_scaled)
            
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
            self._visualize_clustering_results(analysis_data, k, anova_stats)
            
            # 保存结果
            self.clustering_results[k] = {
                'data': analysis_data,
                'anova_stats': anova_stats,
                'result_summary': result_df
            }
    
    def _visualize_clustering_results(self, data, k, anova_stats):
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
        plt.savefig(f'clustering_results_k{k}.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def survival_analysis(self):
        """
        执行生存分析（如果lifelines可用）
        """
        if not LIFELINES_AVAILABLE:
            print("lifelines库不可用，跳过生存分析")
            return
        
        print("\n=== 执行生存分析 ===")
        
        # 整体Kaplan-Meier分析
        kmf = KaplanMeierFitter()
        kmf.fit(self.survival_data['时间'], event_observed=self.survival_data['事件'])
        
        plt.figure(figsize=(10, 6))
        kmf.plot_survival_function()
        plt.title('整体生存函数 (Y染色体浓度未达到4%的概率)')
        plt.xlabel('孕周')
        plt.ylabel('生存概率')
        plt.grid(True)
        plt.savefig('overall_survival_curve.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # 按BMI分组分析
        self.survival_data['BMI组'] = pd.cut(self.survival_data['BMI'], 
                                           bins=[0, 25, 30, 35, 40, float('inf')], 
                                           labels=['<25', '25-30', '30-35', '35-40', '40+'])
        
        plt.figure(figsize=(12, 8))
        for group in self.survival_data['BMI组'].unique():
            if pd.isna(group):
                continue
            group_data = self.survival_data[self.survival_data['BMI组'] == group]
            if len(group_data) > 0:  # 确保有数据
                kmf.fit(group_data['时间'], event_observed=group_data['事件'], label=f'BMI {group}')
                kmf.plot_survival_function()
        
        plt.title('按BMI分组的生存函数')
        plt.xlabel('孕周')
        plt.ylabel('生存概率')
        plt.legend()
        plt.grid(True)
        plt.savefig('bmi_grouped_survival_curves.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Cox比例风险模型（修复收敛问题）
        try:
            # 只使用BMI作为协变量，避免共线性问题
            cox_data = self.survival_data[['时间', '事件', 'BMI']].copy()
            
            # 检查数据质量
            print(f"Cox模型数据量: {len(cox_data)}")
            print(f"事件数: {cox_data['事件'].sum()}")
            print(f"BMI范围: {cox_data['BMI'].min():.2f} - {cox_data['BMI'].max():.2f}")
            
            cph = CoxPHFitter()
            cph.fit(cox_data, duration_col='时间', event_col='事件')
            
            print("\nCox比例风险模型结果:")
            print(cph.print_summary())
            
            plt.figure(figsize=(10, 6))
            cph.plot()
            plt.title('Cox模型风险比')
            plt.grid(True)
            plt.savefig('cox_model_hazard_ratios.png', dpi=300, bbox_inches='tight')
            plt.show()
            
        except Exception as e:
            print(f"Cox模型拟合失败: {e}")
            print("跳过Cox模型分析")
    
    def comprehensive_analysis(self, use_elbow_only=True):
        """
        执行综合分析
        
        参数:
        use_elbow_only: 是否只使用肘部法选择K值
        """
        print("开始执行综合分析...")
        
        # 聚类分析
        self.perform_clustering_analysis(use_elbow_only=use_elbow_only)
        
        # 生存分析
        self.survival_analysis()
        
        print("\n分析完成！所有图片已保存到当前文件夹。")

# 使用示例
if __name__ == "__main__":
    # 创建分析实例
    analyzer = NIPTComprehensiveAnalysis('孕周 BMI Y染色体 全.xlsx')
    
    # 执行综合分析（使用肘部法推荐的K=4）
    analyzer.comprehensive_analysis(use_elbow_only=True)
