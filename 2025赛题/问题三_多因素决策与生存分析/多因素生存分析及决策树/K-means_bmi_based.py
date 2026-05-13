import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from scipy import stats
from scipy.interpolate import interp1d
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LinearRegression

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
        self.bmi_time_model = None # 新增：用于存储回归模型
        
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
    
    def _fit_bmi_time_model(self):
        """
        使用已达标的数据，拟合一个BMI与达标时间的线性回归模型，
        用于改进预测时的回退机制。
        """
        print("正在拟合BMI-达标时间回归模型用于回退预测...")
        
        # 筛选出事件已发生（已达标）的数据
        observed_data = self.survival_data[self.survival_data['事件'] == 1]
        
        if len(observed_data) < 10: # 如果可用的数据点太少，就放弃拟合
            print("警告: 可用于拟合回归模型的数据不足，将使用默认回退机制。")
            self.bmi_time_model = None
            return

        # 准备X和Y
        X = observed_data[['BMI']] # scikit-learn需要二维数组作为输入
        y = observed_data['时间']
        
        # 创建并拟合模型
        self.bmi_time_model = LinearRegression()
        self.bmi_time_model.fit(X, y)
        
        intercept = self.bmi_time_model.intercept_
        coef = self.bmi_time_model.coef_[0]
        
        print(f"回归模型拟合完成。公式: 达标时间 ≈ {intercept:.2f} + {coef:.2f} * BMI")
        
    def _fallback_prediction(self, bmi):
        """
        统一的回退预测方法
        优先使用拟合的回归模型，否则使用硬编码公式
        """
        if self.bmi_time_model:
            # 使用训练好的模型预测（需要二维数组输入）
            predicted_week = self.bmi_time_model.predict(np.array([[bmi]]))[0]
        else:
            # 模型不可用时使用旧公式
            predicted_week = 15 + (bmi - 25) * 0.5
        
        # 确保预测值在10-30周的合理范围内
        return float(max(10, min(30, predicted_week)))
    
    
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
                # 事件发生 - 直接取首次达标的时间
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
    
    def predict_all_women_times(self):
        """
        对所有孕妇使用四种方法预测达标时间，并更新生存数据
        """
        print("\n正在对所有孕妇进行达标时间预测...")
        
        # 在预测前，先拟合BMI-时间回归模型
        self._fit_bmi_time_model()
        
        prediction_results = {}
        updated_times = []
        
        for _, row in self.survival_data.iterrows():
            code = row['孕妇代码']
            
            # 获取该孕妇的详细数据
            woman_data = self.df_male[self.df_male['孕妇代码'] == code].sort_values('检测孕周')
            
            predictions = {}
            
            # 1. 改进的线性插值法
            pred_linear = self._improved_linear_prediction(woman_data)
            if pred_linear is not None:
                predictions['linear'] = pred_linear
            
            # 2. 改进的LMM模型
            pred_lmm = self._improved_lmm_prediction(woman_data)
            if pred_lmm is not None:
                predictions['lmm'] = pred_lmm
            
            # 3. 改进的生存分析
            pred_survival = self._improved_survival_prediction(woman_data)
            if pred_survival is not None:
                predictions['survival'] = pred_survival
            
            # 4. 基于BMI的预测
            pred_bmi = self._bmi_based_prediction(woman_data, target_concentration=0.04)
            if pred_bmi is not None:
                predictions['bmi_based'] = pred_bmi
            
            if predictions:
                # 使用四种方法的平均值作为最终预测时间
                predicted_time = np.mean(list(predictions.values()))
                prediction_results[code] = predictions
                updated_times.append(predicted_time)
            else:
                # 如果所有方法都失败，使用原始时间
                updated_times.append(row['时间'])
        
        # 更新生存数据中的时间
        self.survival_data['时间'] = updated_times
        # 将所有孕妇标记为事件发生（因为我们现在有了预测的达标时间）
        self.survival_data['事件'] = 1
        
        self.prediction_results = prediction_results
        print(f"完成对所有{len(self.survival_data)}个孕妇的达标时间预测")
        
        return prediction_results
    
    def plot_elbow_method(self, max_k=10):
        """
        使用肘部法确定最佳聚类数，并输出图像
        """
        if self.survival_data is None:
            print("正在加载数据...")
            self.load_and_preprocess_data()
        
        bmi_data = self.survival_data['BMI'].values.reshape(-1, 1)
        distortions = []
        K = range(1, max_k+1)
        
        for k in K:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10).fit(bmi_data)
            distortions.append(kmeans.inertia_)  # 簇内平方和
            
        plt.figure(figsize=(8, 6))
        plt.plot(K, distortions, 'bx-')
        plt.xlabel('聚类数 k')
        plt.ylabel('簇内平方和 (Inertia)')
        plt.title('肘部法确定最佳聚类数')
        plt.axvline(x=3, color='red', linestyle='--', label='最佳k=3')
        plt.legend()
        plt.savefig('elbow_method.png', dpi=300, bbox_inches='tight')
        plt.show()

    def create_bmi_groups(self, method='clinical', n_clusters=3):
        """
        创建不重叠的BMI分组
        
        参数:
        method: 分组方法，'clinical'（临床经验）, 'quantile'（分位数）, 或 'kmeans'（一维K-means聚类）
        n_clusters: 当method='kmeans'时，指定聚类的数量
        """
        if method == 'clinical':
            # 使用题目中提到的临床经验分组
            bins = [20, 28, 32, 36, 40, float('inf')]
            labels = ['[20,28)', '[28,32)', '[32,36)', '[36,40)', '40+']
        elif method == 'quantile':
            # 使用分位数分组，确保每组样本量相近
            quantiles = [i / n_clusters for i in range(n_clusters + 1)] # 动态生成分位数
            bins = self.survival_data['BMI'].quantile(quantiles).unique() # unique避免边界重合
            labels = [f'Quantile {i+1}' for i in range(len(bins)-1)]
        elif method == 'kmeans':
            print(f"正在使用K-means进行BMI智能分组 (k={n_clusters})...")
            # 提取BMI数据并转换为K-means需要的格式 (N_samples, N_features)
            bmi_data = self.survival_data['BMI'].values.reshape(-1, 1)
            
            # 运行K-means
            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            kmeans.fit(bmi_data)
            
            # 获取聚类中心并排序
            centroids = np.sort(kmeans.cluster_centers_.flatten())
            
            # 计算分界点（相邻中心的中点）
            bins = (centroids[:-1] + centroids[1:]) / 2
            
            # 添加整个范围的起始和结束点
            bins = np.concatenate(([self.survival_data['BMI'].min()], bins, [self.survival_data['BMI'].max()]))
            # 确保边界是唯一的，以防数据分布极端
            bins = np.unique(bins) 
            
            labels = [f'Cluster {i+1}' for i in range(len(bins)-1)]
        else:
            raise ValueError("method必须是'clinical', 'quantile'或'kmeans'")
        
        # 应用分组
        self.survival_data['BMI组'] = pd.cut(
            self.survival_data['BMI'], 
            bins=bins, 
            labels=labels,
            right=False,
            include_lowest=True
        )
        
        self.bmi_groups = self.survival_data.groupby('BMI组')
        if method != 'clinical':
            print("\nBMI分组结果:")
            for group_name, group_data in self.bmi_groups:
                if group_data.empty:
                    continue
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
    
        # 在预测前，先拟合BMI-时间回归模型
        self._fit_bmi_time_model()
        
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
        pred_bmi = self._bmi_based_prediction(woman_data, target_concentration=0.04)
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
        
        # 检查是否已经达标 - 如果已达标，使用插值法重新计算更精确的时间
        if max(concentrations) >= target_concentration:
            # 找到首次达标的时间点
            first_达标_idx = np.where(concentrations >= target_concentration)[0][0]
            if first_达标_idx == 0:
                # 如果第一个点就达标，直接返回
                return float(weeks[0])
            else:
                # 使用插值法计算更精确的达标时间
                try:
                    f = interp1d(concentrations[:first_达标_idx+1], weeks[:first_达标_idx+1], 
                               kind='linear', bounds_error=False, fill_value='extrapolate')
                    predicted_week = f(target_concentration)
                    return float(predicted_week)
                except:
                    return float(weeks[first_达标_idx])
        
        # 如果只有一个数据点，使用简单的线性外推
        if len(weeks) == 1:
            bmi = woman_data['孕妇BMI'].iloc[0]
            return self._fallback_prediction(bmi)
            
        # 检查是否有上升趋势
        if concentrations[-1] <= concentrations[0]:
            # 如果没有上升趋势，使用基于BMI的估计
            bmi = woman_data['孕妇BMI'].iloc[0]
            return self._fallback_prediction(bmi)
        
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
        return self._fallback_prediction(bmi)

    def _improved_lmm_prediction(self, woman_data, target_concentration=0.04):
        """
        改进的LMM模型预测
        """
        if len(woman_data) < 1:
            return None
        
        weeks = woman_data['检测孕周'].values
        concentrations = woman_data['Y染色体浓度'].values
        bmi = woman_data['孕妇BMI'].iloc[0]
        
        # 检查是否已经达标 - 如果已达标，使用LMM模型重新计算更精确的时间
        if max(concentrations) >= target_concentration:
            # 找到首次达标的时间点
            first_达标_idx = np.where(concentrations >= target_concentration)[0][0]
            if first_达标_idx == 0:
                return float(weeks[0])
            else:
                # 使用LMM模型计算更精确的达标时间
                try:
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
                    
                    result = minimize_scalar(objective, bounds=(min(weeks_std), max(weeks_std) + 5), method='bounded')
                    
                    if result.success:
                        predicted_week_std = result.x
                        predicted_week = predicted_week_std * np.std(weeks) + np.mean(weeks)
                        
                        if predicted_week < 30:
                            return float(predicted_week)
                except:
                    pass
                return float(weeks[first_达标_idx])
        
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
        bmi = woman_data['孕妇BMI'].iloc[0]
        return self._fallback_prediction(bmi)

    def _improved_survival_prediction(self, woman_data, target_concentration=0.04):
        """
        改进的生存分析预测
        """
        if len(woman_data) < 1:
            return None
        
        weeks = woman_data['检测孕周'].values
        concentrations = woman_data['Y染色体浓度'].values
        
        # 检查是否已经达标 - 如果已达标，使用线性外推法重新计算更精确的时间
        if max(concentrations) >= target_concentration:
            # 找到首次达标的时间点
            first_达标_idx = np.where(concentrations >= target_concentration)[0][0]
            if first_达标_idx == 0:
                return float(weeks[0])
            else:
                # 使用线性外推法计算更精确的达标时间
                if first_达标_idx > 0:
                    concentration_changes = np.diff(concentrations[:first_达标_idx+1])
                    week_changes = np.diff(weeks[:first_达标_idx+1])
                    
                    if len(concentration_changes) > 0 and np.mean(week_changes) > 0:
                        growth_rate = np.mean(concentration_changes) / np.mean(week_changes)
                        if growth_rate > 0:
                            # 从最后一个未达标的点开始外推
                            last_未达标_idx = first_达标_idx - 1
                            current_week = weeks[last_未达标_idx]
                            current_conc = concentrations[last_未达标_idx]
                            
                            time_to_target = (target_concentration - current_conc) / growth_rate
                            predicted_week = current_week + time_to_target
                            
                            if predicted_week > current_week and predicted_week < 30:
                                return float(predicted_week)
                return float(weeks[first_达标_idx])
        
        # 如果只有一个数据点，使用基于BMI的估计
        if len(weeks) == 1:
            bmi = woman_data['孕妇BMI'].iloc[0]
            return self._fallback_prediction(bmi)
        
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
        return self._fallback_prediction(bmi)

    def _bmi_based_prediction(self, woman_data, target_concentration=0.04):
        """
        基于BMI的预测方法
        """
        weeks = woman_data['检测孕周'].values
        concentrations = woman_data['Y染色体浓度'].values
        bmi = woman_data['孕妇BMI'].iloc[0]
        
        # 检查是否已经达标 - 如果已达标，使用BMI模型重新计算更精确的时间
        if max(concentrations) >= target_concentration:
            # 找到首次达标的时间点
            first_达标_idx = np.where(concentrations >= target_concentration)[0][0]
            if first_达标_idx == 0:
                return float(weeks[0])
            else:
                # 使用BMI模型计算更精确的达标时间
                # 基于BMI的简单线性关系
                estimated_week = 12 + (bmi - 20) * 0.3
                estimated_week = max(10, min(30, estimated_week))
                
                # 如果BMI预测的时间在观测范围内，使用BMI预测
                if estimated_week <= max(weeks):
                    return float(estimated_week)
                else:
                    return float(weeks[first_达标_idx])
        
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
            # 使用80%分位数作为最佳时点（修复：按列判断而不是按 DataFrame 整体掩码）
            kmf = KaplanMeierFitter()
            kmf.fit(group_data['时间'], event_observed=group_data['事件'])
            survival_function = kmf.survival_function_
            # 取生存函数的第一列（通常就是生存概率）
            surv = survival_function.iloc[:, 0]

            # 找到生存概率首次 <= 0.2 的时间点（80%已达标）
            mask = surv <= 0.2
            if mask.any():
                optimal_time = float(surv[mask].index[0])
            else:
                # 回退到经验分位数（80%）
                optimal_time = float(group_data['时间'].quantile(0.8))

                
        elif method == 'weighted_risk':
            # 使用风险加权方法
            optimal_time = self.calculate_weighted_optimal_time(group_data)
            
        return optimal_time

    def calculate_weighted_optimal_time(self, group_data):
        """
        计算风险加权的最佳时点（改为使用 score = 达标_prob * (1 - 风险权重) 并取最大值）
        """
        if len(group_data) == 0:
            return 15

        # 拟合Kaplan-Meier模型
        kmf = KaplanMeierFitter()
        kmf.fit(group_data['时间'], event_observed=group_data['事件'])

        # 准备用于插值的数组（确保是float）
        survival_function = kmf.survival_function_
        times_idx = np.asarray(survival_function.index).astype(float)
        surv_vals = survival_function.values.flatten().astype(float)

        # 定义时间搜索范围（10-30周）
        time_range = np.arange(10, 30, 0.1)

        best_score = -np.inf
        optimal_time = 15  # 默认值

        for t in time_range:
            # 插值拿到该时间点的生存概率
            survival_prob = float(np.interp(t, times_idx, surv_vals))
            达标_prob = 1 - survival_prob
            risk_weight = self.calculate_risk_weight(t)

            # 评分函数：偏好高达标概率且风险权重低的时间点
            # score = 达标_prob * (1 - risk_weight)
            score = 达标_prob * (1 - risk_weight)

            if score > best_score:
                best_score = score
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
        suffix = f"_{getattr(self, 'last_method', 'result')}"
        plt.savefig(f'bmi_groups_survival_curves{suffix}.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # 2. 绘制BMI分组和最佳时点的关系（使用风险加权时点）
        bmi_ranges = []
        optimal_times = []
        group_names = []
        
        for group_name, group_data in self.bmi_groups:
            if len(group_data) == 0:
                continue
            bmi_ranges.append((group_data['BMI'].min(), group_data['BMI'].max()))
            # 使用风险加权时点作为最佳NIPT时点
            optimal_times.append(self.optimal_time_points[group_name])
            group_names.append(group_name)
        
        # 计算每个组的中点BMI
        bmi_midpoints = [(r[0] + r[1]) / 2 for r in bmi_ranges]
        
        plt.figure(figsize=(12, 8))
        plt.scatter(bmi_midpoints, optimal_times, s=100, color='red', alpha=0.7)
        
        # 添加组标签
        for i, group in enumerate(group_names):
            plt.annotate(group, (bmi_midpoints[i], optimal_times[i]), 
                            xytext=(5, 5), textcoords='offset points')
        
        # 绘制趋势线
        if len(bmi_midpoints) > 1:
            z = np.polyfit(bmi_midpoints, optimal_times, 1)
            p = np.poly1d(z)
            plt.plot(bmi_midpoints, p(bmi_midpoints), "r--", linewidth=2)
        
        plt.title('BMI与最佳NIPT时点的关系（风险加权时点）')
        plt.xlabel('BMI中点')
        plt.ylabel('最佳NIPT时点（周）')
        plt.grid(True, alpha=0.3)
        plt.savefig(f'bmi_vs_optimal_time{suffix}.png', dpi=300, bbox_inches='tight')
        plt.show()
        
    def plot_clusters_with_percentiles(self):
        """
        绘制BMI-达标时间散点图，用不同颜色标注聚类结果，
        并标记每个聚类的风险加权时点。
        """
        if self.bmi_groups is None:
            print("请先运行 create_bmi_groups()")
            return
        
        plt.figure(figsize=(12, 8))
        
        colors = plt.cm.viridis(np.linspace(0, 1, len(self.bmi_groups)))
        
        for i, (group_name, group_data) in enumerate(self.bmi_groups):
            if len(group_data) == 0:
                continue
            plt.scatter(group_data['BMI'], group_data['时间'], 
                        s=50, c=[colors[i]], label=group_name, alpha=0.6)
            
            # 使用风险加权时点
            weighted_time = self.calculate_optimal_time_for_group(group_data, method='weighted_risk')
            bmi_mid = group_data['BMI'].mean()
            
            plt.scatter(bmi_mid, weighted_time, 
                        s=200, c=[colors[i]], edgecolors='black', marker='X')
            plt.text(bmi_mid, weighted_time+0.3, f"{weighted_time:.2f}周", 
                     ha='center', fontsize=10, weight='bold')
        
        plt.xlabel("孕妇BMI")
        plt.ylabel("达标时间（周）")
        plt.title("BMI-达标时间分布及聚类风险加权时点")
        plt.legend()
        suffix = f"_{getattr(self, 'last_method', 'result')}"
        plt.savefig(f'bmi_clusters_percentiles{suffix}.png', dpi=300, bbox_inches='tight')
        plt.show()


    def full_analysis(self, method='clinical', n_clusters=3):
        """
        执行完整的BMI分组和最佳时点分析
        
        参数:
        method: BMI分组方法，'clinical'或'quantile'
        """
        print(f"开始执行基于BMI分组的综合分析...(方法：{method})")
        
        self.last_method = method   # <-- 新增：记录本次分析的方法，用于生成不同文件名
        # 数据预处理
        self.load_and_preprocess_data()
        
        # 对所有孕妇进行达标时间预测
        self.predict_all_women_times()
        
        # 创建BMI分组
        self.create_bmi_groups(method=method, n_clusters=n_clusters)
        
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
        self.plot_clusters_with_percentiles()
        
        print("\n分析完成！所有图片已保存到当前文件夹。")
        
        return self.optimal_time_points, error_impact


# 使用示例
if __name__ == "__main__":
    # 创建分析实例
    analyzer = NIPTBMIAnalysis('孕周 BMI Y染色体 全.xlsx')  
    analyzer.plot_elbow_method(max_k=10)

    # 执行综合分析（使用K-means智能分组，分成4组）
    analyzer.full_analysis(method='kmeans', n_clusters=3)
    # 执行综合分析（使用临床经验分组）
    # analyzer.full_analysis(method='clinical')
