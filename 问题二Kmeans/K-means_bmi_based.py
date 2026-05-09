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

class NIPTBMIAnalysis:
    def __init__(self, excel_file):
        """
        基于BMI分组的NIPT分析类
        
        参数:
        excel_file: Excel文件路径
        """
        self.df = pd.read_excel(excel_file)
        self.df_male = None
        self.survival_data = None
        self.bmi_groups = None
        self.optimal_time_points = None
        self.prediction_results = {}
        
    def load_and_preprocess_data(self):
        """
        数据加载和预处理
        """
        print("正在加载和预处理数据...")
        
        # 筛选男胎孕妇
        self.df_male = self.df.dropna(subset=['Y染色体浓度'])
        print(f"男胎孕妇数据量: {len(self.df_male)}")
        
        # 构建生存分析数据集
        self._build_survival_data()
        
        print("数据预处理完成")
        return self.survival_data
    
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
            age = group_sorted.iloc[0].get('孕妇年龄', 30)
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
    
    def create_bmi_groups(self, method='clinical'):
        """
        创建不重叠的BMI分组
        
        参数:
        method: 分组方法，'clinical'（临床经验分组）或 'quantile'（分位数分组）
        """
        if method == 'clinical':
            # 使用题目中提到的临床经验分组
            bins = [20, 28, 32, 36, 40, float('inf')]
            labels = ['[20,28)', '[28,32)', '[32,36)', '[36,40)', '40+']
        elif method == 'quantile':
            # 使用分位数分组，确保每组样本量相近
            quantiles = [0, 0.2, 0.4, 0.6, 0.8, 1.0]
            bins = self.survival_data['BMI'].quantile(quantiles).values
            labels = [f'Q{i+1}' for i in range(len(bins)-1)]
        else:
            raise ValueError("method必须是'clinical'或'quantile'")
        
        # 应用分组
        self.survival_data['BMI组'] = pd.cut(
            self.survival_data['BMI'], 
            bins=bins, 
            labels=labels,
            right=False,
            include_lowest=True
        )
        
        self.bmi_groups = self.survival_data.groupby('BMI组')
        
        print("\nBMI分组结果:")
        for group_name, group_data in self.bmi_groups:
            bmi_min = group_data['BMI'].min()
            bmi_max = group_data['BMI'].max()
            event_count = group_data['事件'].sum()
            print(f"  {group_name}: BMI范围[{bmi_min:.1f}, {bmi_max:.1f}], 样本数{len(group_data)}, 事件数{event_count}")
        
        return self.bmi_groups
    
    def predict_missing_times_improved(self):
        """
        改进的未达标孕妇预测方法
        """
        print("\n正在为未达标孕妇预测达标时间...")
        
        # 获取未达标孕妇
        censored_data = self.survival_data[self.survival_data['事件'] == 0]
        print(f"未达标孕妇数量: {len(censored_data)}")
        
        prediction_results = {}
        
        for _, row in censored_data.iterrows():
            code = row['孕妇代码']
            print(f"\n正在预测孕妇 {code}...")
            
            # 获取该孕妇的详细数据
            woman_data = self.df_male[self.df_male['孕妇代码'] == code].sort_values('检测孕周')
            
            predictions = {}
            
            # 1. 改进的线性插值法
            pred_linear = self._improved_linear_prediction(woman_data)
            if pred_linear is not None:
                predictions['linear'] = pred_linear
                print(f"  Linear预测: {pred_linear:.2f}周")
            
            # 2. 改进的LMM模型
            pred_lmm = self._improved_lmm_prediction(woman_data)
            if pred_lmm is not None:
                predictions['lmm'] = pred_lmm
                print(f"  LMM预测: {pred_lmm:.2f}周")
            
            # 3. 改进的生存分析
            pred_survival = self._improved_survival_prediction(woman_data)
            if pred_survival is not None:
                predictions['survival'] = pred_survival
                print(f"  Survival预测: {pred_survival:.2f}周")
            
            # 4. 基于BMI的预测（新增）
            pred_bmi = self._bmi_based_prediction(woman_data)
            if pred_bmi is not None:
                predictions['bmi_based'] = pred_bmi
                print(f"  BMI-based预测: {pred_bmi:.2f}周")
            
            if predictions:
                prediction_results[code] = predictions
                print(f"  预测完成: {predictions}")
            else:
                print(f"  所有方法预测失败")
        
        # 比较预测方法
        self._compare_prediction_methods(prediction_results)
        
        # 使用多种方法的平均值
        predicted_times = {}
        for code, predictions in prediction_results.items():
            predicted_times[code] = np.mean(list(predictions.values()))
        
        # 更新生存数据
        if predicted_times:
            for code, pred_time in predicted_times.items():
                mask = self.survival_data['孕妇代码'] == code
                self.survival_data.loc[mask, '时间'] = pred_time
                self.survival_data.loc[mask, '事件'] = 1  # 标记为事件发生
        
        self.prediction_results = prediction_results
        return prediction_results
    
    def _improved_linear_prediction(self, woman_data, target_concentration=0.04):
        """
        改进的线性插值预测
        """
        if len(woman_data) < 1:
            return None
        
        weeks = woman_data['检测孕周'].values
        concentrations = woman_data['Y染色体浓度'].values
        
        # 检查是否已经达标
        if max(concentrations) >= target_concentration:
            return float(weeks[concentrations >= target_concentration][0])
        
        # 如果只有一个数据点，使用简单的线性外推
        if len(weeks) == 1:
            # 基于BMI的简单估计
            bmi = woman_data['孕妇BMI'].iloc[0]
            # 高BMI通常达标更晚
            estimated_week = 15 + (bmi - 25) * 0.5  # 简单线性关系
            return float(estimated_week)
        
        # 检查是否有上升趋势
        if concentrations[-1] <= concentrations[0]:
            # 如果没有上升趋势，使用基于BMI的估计
            bmi = woman_data['孕妇BMI'].iloc[0]
            estimated_week = 15 + (bmi - 25) * 0.5
            return float(estimated_week)
        
        # 使用线性插值预测
        try:
            f = interp1d(concentrations, weeks, kind='linear', bounds_error=False, fill_value='extrapolate')
            predicted_week = f(target_concentration)
            
            if predicted_week > max(weeks) and predicted_week < 30:
                return float(predicted_week)
        except:
            pass
        
        # 如果插值失败，使用基于BMI的估计
        bmi = woman_data['孕妇BMI'].iloc[0]
        estimated_week = 15 + (bmi - 25) * 0.5
        return float(estimated_week)
    
    def _improved_lmm_prediction(self, woman_data, target_concentration=0.04):
        """
        改进的LMM模型预测
        """
        if len(woman_data) < 1:
            return None
        
        weeks = woman_data['检测孕周'].values
        bmi = woman_data['孕妇BMI'].iloc[0]
        
        # 标准化
        weeks_std = (weeks - np.mean(weeks)) / np.std(weeks) if np.std(weeks) > 0 else weeks
        bmi_std = (bmi - self.survival_data['BMI'].mean()) / self.survival_data['BMI'].std()
        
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
                    return float(predicted_week)
        except:
            pass
        
        # 如果优化失败，使用基于BMI的估计
        estimated_week = 15 + (bmi - 25) * 0.5
        return float(estimated_week)
    
    def _improved_survival_prediction(self, woman_data, target_concentration=0.04):
        """
        改进的生存分析预测
        """
        if len(woman_data) < 1:
            return None
        
        weeks = woman_data['检测孕周'].values
        concentrations = woman_data['Y染色体浓度'].values
        
        # 检查是否已经达标
        if max(concentrations) >= target_concentration:
            return float(weeks[concentrations >= target_concentration][0])
        
        # 如果只有一个数据点，使用基于BMI的估计
        if len(weeks) == 1:
            bmi = woman_data['孕妇BMI'].iloc[0]
            estimated_week = 15 + (bmi - 25) * 0.5
            return float(estimated_week)
        
        # 使用线性外推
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
                    return float(predicted_week)
        
        # 如果外推失败，使用基于BMI的估计
        bmi = woman_data['孕妇BMI'].iloc[0]
        estimated_week = 15 + (bmi - 25) * 0.5
        return float(estimated_week)
    
    def _bmi_based_prediction(self, woman_data):
        """
        基于BMI的预测方法
        """
        bmi = woman_data['孕妇BMI'].iloc[0]
        
        # 基于BMI的简单线性关系
        # 高BMI通常达标更晚
        estimated_week = 12 + (bmi - 20) * 0.3
        
        # 确保在合理范围内
        estimated_week = max(10, min(30, estimated_week))
        
        return float(estimated_week)
    
    def _compare_prediction_methods(self, prediction_results):
        """
        比较不同预测方法的差异
        """
        print("\n=== 预测方法比较分析 ===")
        
        if not prediction_results:
            print("没有预测结果可供比较")
            return
        
        # 提取各方法的预测值
        methods_data = {}
        for method in ['linear', 'lmm', 'survival', 'bmi_based']:
            methods_data[method] = []
        
        for code, predictions in prediction_results.items():
            for method in methods_data:
                if method in predictions:
                    methods_data[method].append(predictions[method])
        
        # 计算统计量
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
        
        return comparison_stats
    
    def calculate_risk_weight(self, week):
        """
        根据孕周计算风险权重（线性趋势）
        """
        if week < 12:
            return 0.0
        elif week > 28:
            return 1.0
        else:
            # 线性插值：12周时为0，28周时为1
            return (week - 12) / (28 - 12)
    
    def calculate_optimal_time_for_group(self, group_data, method='weighted_risk'):
        """
        计算特定BMI组的最佳NIPT时点
        
        参数:
        group_data: 该组的数据
        method: 计算方法，'median'（中位数）、'percentile'（分位数）或 'weighted_risk'（风险加权）
        """
        if len(group_data) == 0:
            return 15  # 默认值
        
        if method == 'median':
            # 使用中位数作为最佳时点
            kmf = KaplanMeierFitter()
            kmf.fit(group_data['时间'], event_observed=group_data['事件'])
            optimal_time = kmf.median_survival_time_
            if pd.isna(optimal_time):
                optimal_time = group_data['时间'].median()
            
        elif method == 'percentile':
            # 使用80%分位数作为最佳时点
            kmf = KaplanMeierFitter()
            kmf.fit(group_data['时间'], event_observed=group_data['事件'])
            survival_function = kmf.survival_function_
            
            try:
                # 找到生存概率首次低于0.2的时间点（80%已达标）
                optimal_time = survival_function[survival_function <= 0.2].index[0]
            except:
                optimal_time = group_data['时间'].quantile(0.8)
                
        elif method == 'weighted_risk':
            # 使用风险加权方法
            optimal_time = self.calculate_weighted_optimal_time(group_data)
            
        return optimal_time
    
    def calculate_weighted_optimal_time(self, group_data):
        """
        计算风险加权的最佳时点
        """
        if len(group_data) == 0:
            return 15
        
        # 拟合Kaplan-Meier模型
        kmf = KaplanMeierFitter()
        kmf.fit(group_data['时间'], event_observed=group_data['事件'])
        
        # 获取生存函数
        survival_function = kmf.survival_function_
        
        # 定义时间搜索范围（10-30周）
        time_range = np.arange(10, 30, 0.1)
        
        # 计算每个时间点的综合风险
        min_risk = float('inf')
        optimal_time = 15  # 默认值
        
        for t in time_range:
            # 获取该时间点的生存概率
            if t in survival_function.index:
                survival_prob = survival_function.loc[t].values[0]
            else:
                # 插值
                survival_prob = np.interp(t, survival_function.index, survival_function.values.flatten())
            
            # 计算达标概率
            达标_prob = 1 - survival_prob
            
            # 计算风险权重
            risk_weight = self.calculate_risk_weight(t)
            
            # 计算综合风险：我们希望最小化 (1-达标概率) * 风险权重
            综合风险 = (1 - 达标_prob) * risk_weight
            
            if 综合风险 < min_risk:
                min_risk = 综合风险
                optimal_time = t
        
        return optimal_time
    
    def analyze_measurement_error(self, error_rates=[0.05, 0.1, 0.15]):
        """
        分析检测误差对结果的影响
        """
        print("\n=== 检测误差分析 ===")
        
        # 保存原始结果
        original_results = self.optimal_time_points.copy()
        
        error_impact = {}
        
        for error_rate in error_rates:
            print(f"\n分析误差率: {error_rate*100}%")
            
            # 模拟检测误差
            simulated_data = self.survival_data.copy()
            n_errors = int(len(simulated_data) * error_rate)
            error_indices = np.random.choice(len(simulated_data), n_errors, replace=False)
            
            for idx in error_indices:
                row = simulated_data.iloc[idx]
                # 随机扰动时间或事件状态
                if np.random.rand() < 0.5:
                    # 扰动时间
                    simulated_data.at[idx, '时间'] = row['时间'] * np.random.uniform(0.9, 1.1)
                else:
                    # 扰动事件状态
                    simulated_data.at[idx, '事件'] = 1 - row['事件']
            
            # 使用模拟数据重新计算最佳时点
            temp_data = self.survival_data
            self.survival_data = simulated_data
            
            # 重新计算每个组的最佳时点
            simulated_results = {}
            for group_name, group_data in self.bmi_groups:
                group_simulated = simulated_data[simulated_data['BMI组'] == group_name]
                optimal_time = self.calculate_optimal_time_for_group(group_simulated)
                simulated_results[group_name] = optimal_time
            
            # 恢复原始数据
            self.survival_data = temp_data
            
            # 计算误差影响
            error_impact[error_rate] = {}
            for group in original_results:
                original_time = original_results[group]
                simulated_time = simulated_results[group]
                error_impact[error_rate][group] = {
                    '原始时点': original_time,
                    '模拟时点': simulated_time,
                    '绝对误差': abs(simulated_time - original_time),
                    '相对误差': abs(simulated_time - original_time) / original_time
                }
            
            print(f"误差率{error_rate*100}%下的最佳时点:")
            for group, time_point in simulated_results.items():
                print(f"  {group}: {time_point:.2f}周")
        
        return error_impact
    
    def visualize_results(self):
        """
        可视化分析结果
        """
        # 1. 绘制各组的生存曲线
        plt.figure(figsize=(15, 10))
        
        for group_name, group_data in self.bmi_groups:
            if len(group_data) == 0:
                continue
                
            kmf = KaplanMeierFitter()
            kmf.fit(group_data['时间'], event_observed=group_data['事件'])
            
            bmi_min = group_data['BMI'].min()
            bmi_max = group_data['BMI'].max()
            
            kmf.plot_survival_function(label=f'{group_name} (BMI {bmi_min:.1f}-{bmi_max:.1f})')
            
            # 标记最佳时点
            optimal_time = self.optimal_time_points[group_name]
            plt.axvline(x=optimal_time, color='red', linestyle='--', alpha=0.5)
            plt.text(optimal_time, 0.5, f'{optimal_time:.1f}周', 
                    rotation=90, verticalalignment='center')
        
        plt.title('各BMI组的生存曲线和最佳NIPT时点')
        plt.xlabel('孕周')
        plt.ylabel('生存概率')
        plt.grid(True)
        plt.legend()
        plt.savefig('bmi_groups_survival_curves.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # 2. 绘制BMI分组和最佳时点的关系
        bmi_ranges = []
        optimal_times = []
        group_names = []
        
        for group_name, group_data in self.bmi_groups:
            if len(group_data) == 0:
                continue
            bmi_ranges.append((group_data['BMI'].min(), group_data['BMI'].max()))
            optimal_times.append(self.optimal_time_points[group_name])
            group_names.append(group_name)
        
        # 计算每个组的中点BMI
        bmi_midpoints = [(r[0] + r[1]) / 2 for r in bmi_ranges]
        
        plt.figure(figsize=(12, 8))
        plt.scatter(bmi_midpoints, optimal_times, s=100)
        
        # 添加组标签
        for i, group in enumerate(group_names):
            plt.annotate(group, (bmi_midpoints[i], optimal_times[i]), 
                         xytext=(5, 5), textcoords='offset points')
        
        # 绘制趋势线
        if len(bmi_midpoints) > 1:
            z = np.polyfit(bmi_midpoints, optimal_times, 1)
            p = np.poly1d(z)
            plt.plot(bmi_midpoints, p(bmi_midpoints), "r--")
        
        plt.title('BMI与最佳NIPT时点的关系')
        plt.xlabel('BMI中点')
        plt.ylabel('最佳NIPT时点（周）')
        plt.grid(True)
        plt.savefig('bmi_vs_optimal_time.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def full_analysis(self, method='clinical'):
        """
        执行完整的BMI分组和最佳时点分析
        
        参数:
        method: BMI分组方法，'clinical'或'quantile'
        """
        print("开始执行基于BMI分组的综合分析...")
        
        # 数据预处理
        self.load_and_preprocess_data()
        
        # 预测未达标孕妇的达标时间
        self.predict_missing_times_improved()
        
        # 创建BMI分组
        self.create_bmi_groups(method=method)
        
        # 计算每个组的最佳NIPT时点
        self.optimal_time_points = {}
        
        print("\n各BMI组的最佳NIPT时点:")
        for group_name, group_data in self.bmi_groups:
            if len(group_data) == 0:
                continue
                
            # 计算不同方法下的最佳时点
            median_time = self.calculate_optimal_time_for_group(group_data, method='median')
            percentile_time = self.calculate_optimal_time_for_group(group_data, method='percentile')
            weighted_time = self.calculate_optimal_time_for_group(group_data, method='weighted_risk')
            
            # 使用风险加权方法作为最终结果
            self.optimal_time_points[group_name] = weighted_time
            
            # 获取BMI范围
            bmi_min = group_data['BMI'].min()
            bmi_max = group_data['BMI'].max()
            
            print(f"\n{group_name} (BMI范围: {bmi_min:.1f}-{bmi_max:.1f}, 样本数: {len(group_data)}):")
            print(f"  中位数时点: {median_time:.2f}周")
            print(f"  80%分位数时点: {percentile_time:.2f}周")
            print(f"  风险加权时点: {weighted_time:.2f}周")
        
        # 分析检测误差的影响
        error_impact = self.analyze_measurement_error()
        
        # 可视化结果
        self.visualize_results()
        
        print("\n分析完成！所有图片已保存到当前文件夹。")
        
        return self.optimal_time_points, error_impact

# 使用示例
if __name__ == "__main__":
    # 创建分析实例
    analyzer = NIPTBMIAnalysis('孕周 BMI Y染色体 全.xlsx')
    
    # 执行综合分析（使用临床经验分组）
    analyzer.full_analysis(method='clinical')
