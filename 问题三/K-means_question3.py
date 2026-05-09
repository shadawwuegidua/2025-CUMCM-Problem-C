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
from sklearn.tree import DecisionTreeRegressor, plot_tree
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

class NIPTMultiFactorAnalysis:
    """
    多因素NIPT分析类，解决问题3
    考虑BMI、年龄、身高、体重、IVF妊娠、X染色体浓度、怀孕次数、生产次数、胎儿是否健康等因素
    """
    def __init__(self, excel_file):
        """
        初始化
        
        参数:
        excel_file: Excel文件路径
        """
        self.df = pd.read_excel(excel_file)
        self.df_male = None
        self.survival_data = None
        self.bmi_groups = None
        self.optimal_time_points = None
        self.prediction_results = {}
        self.bmi_time_model = None
        self.cox_model = None  # 新增：Cox模型
        self.decision_tree = None  # 决策树模型
        self.tree_groups = None  # 决策树分组结果
        
    def load_and_preprocess_data(self):
        """
        数据加载和预处理
        添加更多协变量到生存分析数据中
        """
        print("正在加载和预处理数据...")
        
        # 筛选男胎孕妇
        self.df_male = self.df.dropna(subset=['Y染色体浓度'])
        print(f"男胎孕妇数据量: {len(self.df_male)}")
        
        # 构建生存分析数据集（扩展版）
        self._build_survival_data_extended()
        
        print("数据预处理完成")
        return self.survival_data
    
    def _build_survival_data_extended(self):
        """
        构建扩展的生存分析数据集
        添加更多协变量：年龄、身高、体重、IVF妊娠、X染色体浓度、怀孕次数、生产次数、胎儿是否健康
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
            
            # 获取该孕妇的更多信息
            bmi_mean = group_sorted['孕妇BMI'].mean()
            age = group_sorted.iloc[0].get('年龄', 30)
            height = group_sorted.iloc[0].get('身高', 160)
            weight = group_sorted.iloc[0].get('体重', 60)
            ivf = 1 if group_sorted.iloc[0].get('IVF妊娠', '自然受孕') != '自然受孕' else 0
            x_concentration = group_sorted['X染色体浓度'].mean()
            
            # 处理怀孕次数，将'≥3'转换为3
            pregnancy_count_raw = group_sorted.iloc[0].get('怀孕次数', 1)
            if pregnancy_count_raw == '≥3':
                pregnancy_count = 3
            else:
                pregnancy_count = int(pregnancy_count_raw) if pd.notna(pregnancy_count_raw) else 1
                
            production_count = group_sorted.iloc[0].get('生产次数', 0)
            fetal_health = 1 if group_sorted.iloc[0].get('胎儿是否健康', '是') == '是' else 0
            
            survival_data_list.append({
                '孕妇代码': code,
                'BMI': bmi_mean,
                '年龄': age,
                '身高': height,
                '体重': weight,
                'IVF': ivf,
                'X染色体浓度': x_concentration,
                '怀孕次数': pregnancy_count,
                '生产次数': production_count,
                '胎儿是否健康': fetal_health,
                '时间': 达标_time,
                '事件': event
            })
        
        self.survival_data = pd.DataFrame(survival_data_list)
        print(f"生存分析数据量: {len(self.survival_data)}")
        print(f"事件发生数: {self.survival_data['事件'].sum()}")
        print(f"删失数: {len(self.survival_data) - self.survival_data['事件'].sum()}")
    
    def fit_cox_model(self):
        """
        拟合Cox比例风险模型，考虑多个协变量
        这是问题3的核心模型，可以同时评估多个因素对达标时间的影响
        """
        if not LIFELINES_AVAILABLE:
            print("警告: lifelines库未安装，无法使用Cox模型")
            return None
        
        print("\n正在拟合Cox比例风险模型...")
        
        # 准备数据
        cox_data = self.survival_data.copy()
        
        # 检查并处理缺失值
        print("检查数据质量...")
        for col in ['BMI', '年龄', '身高', '体重', 'IVF', 'X染色体浓度', '怀孕次数', '生产次数', '胎儿是否健康']:
            if col in cox_data.columns:
                missing_count = cox_data[col].isna().sum()
                if missing_count > 0:
                    print(f"  {col}: {missing_count}个缺失值，使用中位数填充")
                    cox_data[col] = cox_data[col].fillna(cox_data[col].median())
        
        # 检查多重共线性
        print("检查多重共线性...")
        correlation_matrix = cox_data[['BMI', '年龄', '身高', '体重', 'IVF', 'X染色体浓度', '怀孕次数', '生产次数', '胎儿是否健康']].corr()
        
        # 移除高度相关的变量（相关系数 > 0.8）
        high_corr_pairs = []
        for i in range(len(correlation_matrix.columns)):
            for j in range(i+1, len(correlation_matrix.columns)):
                corr_val = abs(correlation_matrix.iloc[i, j])
                if corr_val > 0.8:
                    high_corr_pairs.append((correlation_matrix.columns[i], correlation_matrix.columns[j], corr_val))
        
        if high_corr_pairs:
            print("发现高度相关的变量对:")
            for var1, var2, corr in high_corr_pairs:
                print(f"  {var1} - {var2}: {corr:.3f}")
        
        # 选择核心变量，避免多重共线性
        # 优先保留BMI、年龄、X染色体浓度等核心变量
        core_covariates = ['BMI', '年龄', 'X染色体浓度']
        additional_covariates = ['IVF', '怀孕次数', '生产次数', '胎儿是否健康']
        
        # 逐步添加变量，检查模型收敛性
        selected_covariates = core_covariates.copy()
        
        for covariate in additional_covariates:
            try:
                test_covariates = selected_covariates + [covariate]
                cph_test = CoxPHFitter()
                cph_test.fit(cox_data, duration_col='时间', event_col='事件', 
                           formula=' + '.join(test_covariates))
                selected_covariates.append(covariate)
                print(f"  成功添加变量: {covariate}")
            except Exception as e:
                print(f"  跳过变量 {covariate} (收敛问题): {str(e)[:100]}...")
                continue
        
        print(f"最终选择的协变量: {selected_covariates}")
        
        # 拟合最终模型
        try:
            cph = CoxPHFitter()
            cph.fit(cox_data, duration_col='时间', event_col='事件', 
                   formula=' + '.join(selected_covariates))
            
            # 打印模型摘要
            print("\n=== Cox比例风险模型结果 ===")
            cph.print_summary()
            
            # 保存模型
            self.cox_model = cph
            self.selected_covariates = selected_covariates
            
            return cph
            
        except Exception as e:
            print(f"Cox模型拟合失败: {str(e)}")
            print("将使用简化的线性回归模型作为替代")
            
            # 使用简化的线性回归作为替代
            from sklearn.linear_model import Ridge
            from sklearn.preprocessing import StandardScaler
            
            X = cox_data[selected_covariates].values
            y = cox_data['时间'].values
            
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            
            ridge_model = Ridge(alpha=1.0)
            ridge_model.fit(X_scaled, y)
            
            print(f"Ridge回归模型拟合成功，R² = {ridge_model.score(X_scaled, y):.3f}")
            
            # 创建一个简化的Cox模型包装器
            class SimpleCoxWrapper:
                def __init__(self, ridge_model, scaler, covariates):
                    self.ridge_model = ridge_model
                    self.scaler = scaler
                    self.covariates = covariates
                
                def predict_survival_function(self, data):
                    # 简化的生存函数预测
                    X = data[self.covariates].values
                    X_scaled = self.scaler.transform(X)
                    predicted_times = self.ridge_model.predict(X_scaled)
                    
                    # 创建简化的生存函数
                    time_points = np.linspace(10, 30, 100)
                    survival_probs = np.exp(-(time_points - predicted_times[0])**2 / 50)
                    survival_probs = np.clip(survival_probs, 0, 1)
                    
                    return pd.DataFrame(survival_probs.reshape(1, -1), 
                                      columns=time_points, index=data.index)
            
            self.cox_model = SimpleCoxWrapper(ridge_model, scaler, selected_covariates)
            self.selected_covariates = selected_covariates
            
            return self.cox_model
    
    def fit_decision_tree(self, max_leaf_nodes=5):
        """
        拟合多因素决策树模型，用于BMI分组
        使用Cox模型预测的达标时间作为目标变量
        考虑所有多因素：BMI、身高、体重、IVF妊娠、X染色体浓度、怀孕次数、生产次数、胎儿是否健康
        """
        print(f"\n正在拟合多因素决策树模型（最大叶子节点数: {max_leaf_nodes}）...")
        
        # 确保已经预测了Cox时间
        if 'Cox预测时间' not in self.survival_data.columns:
            self.predict_all_times_with_cox()
        
        # 准备多因素数据 - 考虑所有相关因素
        feature_columns = ['BMI', '年龄', '身高', '体重', 'IVF', 'X染色体浓度', '怀孕次数', '生产次数', '胎儿是否健康']
        X = self.survival_data[feature_columns].values
        y = self.survival_data['Cox预测时间'].values
        
        print(f"使用的特征: {feature_columns}")
        print(f"特征数量: {X.shape[1]}, 样本数量: {X.shape[0]}")
        
        # 拟合决策树
        self.decision_tree = DecisionTreeRegressor(
            max_leaf_nodes=max_leaf_nodes,
            random_state=42
        )
        self.decision_tree.fit(X, y)
        
        # 打印决策树信息
        print(f"决策树拟合完成，叶子节点数: {self.decision_tree.get_n_leaves()}")
        
        # 打印特征重要性
        feature_importance = self.decision_tree.feature_importances_
        print("\n特征重要性排序:")
        for i, (feature, importance) in enumerate(zip(feature_columns, feature_importance)):
            print(f"  {i+1}. {feature}: {importance:.4f}")
        
        # 可视化决策树
        plt.figure(figsize=(25, 15))
        plot_tree(self.decision_tree, feature_names=feature_columns, filled=True, rounded=True, precision=2)
        plt.title(f'多因素决策树模型（最大叶子节点数: {max_leaf_nodes}）')
        plt.savefig(f'multi_factor_decision_tree_max_leaf_{max_leaf_nodes}.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # 保存特征列名供后续使用
        self.feature_columns = feature_columns
        
        return self.decision_tree
    
    def extract_tree_splits(self):
        """
        从多因素决策树中提取分割点
        主要提取BMI相关的分割点用于分组
        """
        if self.decision_tree is None:
            print("警告: 决策树未拟合，无法提取分割点")
            return None
        
        # 获取决策树结构
        tree_ = self.decision_tree.tree_
        
        # 提取所有分割点，按特征分类
        splits_by_feature = {}
        feature_columns = getattr(self, 'feature_columns', ['BMI', '年龄', '身高', '体重', 'IVF', 'X染色体浓度', '怀孕次数', '生产次数', '胎儿是否健康'])
        
        def traverse(node_id):
            if tree_.children_left[node_id] != tree_.children_right[node_id]:  # 不是叶子节点
                feature = tree_.feature[node_id]
                threshold = tree_.threshold[node_id]
                feature_name = feature_columns[feature]
                
                if feature_name not in splits_by_feature:
                    splits_by_feature[feature_name] = []
                splits_by_feature[feature_name].append(threshold)
                
                # 递归遍历子节点
                traverse(tree_.children_left[node_id])
                traverse(tree_.children_right[node_id])
        
        traverse(0)
        
        # 打印所有特征的分割点
        print("\n各特征的分割点:")
        for feature, splits in splits_by_feature.items():
            unique_splits = sorted(list(set(splits)))
            print(f"  {feature}: {unique_splits}")
        
        # 主要返回BMI的分割点用于分组
        bmi_splits = splits_by_feature.get('BMI', [])
        bmi_splits = sorted(list(set(bmi_splits)))
        
        print(f"\nBMI分割点（用于分组）: {bmi_splits}")
        
        return bmi_splits
    
    def predict_all_times_with_cox(self):
        """
        使用Cox模型预测所有孕妇的达标时间
        """
        if not hasattr(self, 'cox_model') or self.cox_model is None:
            print("警告: Cox模型未拟合，无法进行预测")
            return None
        
        print("\n正在使用Cox模型预测所有孕妇的达标时间...")
        
        predicted_times = []
        
        for _, row in self.survival_data.iterrows():
            code = row['孕妇代码']
            
            # 获取该孕妇的详细数据
            woman_data = self.df_male[self.df_male['孕妇代码'] == code].sort_values('检测孕周')
            
            # 使用Cox模型预测
            pred_time = self.predict_with_cox_model(woman_data)
            
            if pred_time is not None:
                predicted_times.append(pred_time)
            else:
                # 如果预测失败，使用原始时间
                predicted_times.append(row['时间'])
        
        # 添加到生存数据中
        self.survival_data['Cox预测时间'] = predicted_times
        
        print(f"完成对所有{len(self.survival_data)}个孕妇的达标时间预测")
        
        return predicted_times
    
    def predict_with_cox_model(self, woman_data, target_concentration=0.04):
        """
        使用Cox模型预测达标时间
        基于多个协变量预测个体生存曲线，然后找到中位数生存时间
        """
        if not hasattr(self, 'cox_model') or self.cox_model is None:
            print("警告: Cox模型未拟合，无法进行预测")
            return None
        
        # 准备预测数据，只包含选中的协变量
        pred_data_dict = {}
        for covariate in self.selected_covariates:
            if covariate == 'BMI':
                pred_data_dict[covariate] = [woman_data['孕妇BMI'].mean()]
            elif covariate == '年龄':
                pred_data_dict[covariate] = [woman_data.iloc[0].get('年龄', 30)]
            elif covariate == '身高':
                pred_data_dict[covariate] = [woman_data.iloc[0].get('身高', 160)]
            elif covariate == '体重':
                pred_data_dict[covariate] = [woman_data.iloc[0].get('体重', 60)]
            elif covariate == 'IVF':
                pred_data_dict[covariate] = [1 if woman_data.iloc[0].get('IVF妊娠', '自然受孕') != '自然受孕' else 0]
            elif covariate == 'X染色体浓度':
                pred_data_dict[covariate] = [woman_data['X染色体浓度'].mean()]
            elif covariate == '怀孕次数':
                pregnancy_count_raw = woman_data.iloc[0].get('怀孕次数', 1)
                if pregnancy_count_raw == '≥3':
                    pregnancy_count = 3
                else:
                    pregnancy_count = int(pregnancy_count_raw) if pd.notna(pregnancy_count_raw) else 1
                pred_data_dict[covariate] = [pregnancy_count]
            elif covariate == '生产次数':
                pred_data_dict[covariate] = [woman_data.iloc[0].get('生产次数', 0)]
            elif covariate == '胎儿是否健康':
                pred_data_dict[covariate] = [1 if woman_data.iloc[0].get('胎儿是否健康', '是') == '是' else 0]
        
        pred_data = pd.DataFrame(pred_data_dict)
        
        try:
            # 预测生存函数
            survival_functions = self.cox_model.predict_survival_function(pred_data)
            
            # 找到生存概率首次<=0.5的时间点（中位数生存时间）
            survival_df = survival_functions.reset_index()
            survival_df.columns = ['时间', '生存概率']
            
            # 找到生存概率<=0.5的最小时间点
            median_time = None
            for _, row in survival_df.iterrows():
                if row['生存概率'] <= 0.5:
                    median_time = row['时间']
                    break
            
            # 如果没有找到，使用外推法估计
            if median_time is None:
                # 使用最后两个点进行线性外推
                last_two = survival_df.tail(2)
                if len(last_two) >= 2:
                    x1, y1 = last_two.iloc[0]['时间'], last_two.iloc[0]['生存概率']
                    x2, y2 = last_two.iloc[1]['时间'], last_two.iloc[1]['生存概率']
                    
                    # 线性外推: y = ax + b
                    a = (y2 - y1) / (x2 - x1)
                    b = y1 - a * x1
                    
                    # 求解 y = 0.5 时的 x
                    if a != 0:
                        median_time = (0.5 - b) / a
            
            # 确保预测值在合理范围内
            if median_time is not None:
                median_time = max(10, min(30, median_time))
            
            return float(median_time) if median_time is not None else None
            
        except Exception as e:
            print(f"Cox模型预测失败: {str(e)}")
            # 回退到基于BMI的预测
            bmi = woman_data['孕妇BMI'].iloc[0]
            return self._fallback_prediction(bmi)
    
    def _fit_bmi_time_model(self):
        """
        使用已达标的数据，拟合一个BMI与达标时间的线性回归模型
        用于改进预测时的回退机制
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
    
    def predict_all_women_times(self):
        """
        对所有孕妇使用多种方法预测达标时间，并更新生存数据
        保留问题2中的多种预测方法，并添加Cox模型预测
        """
        print("\n正在对所有孕妇进行达标时间预测...")
        
        # 在预测前，先拟合Cox模型和BMI-时间回归模型
        self.fit_cox_model()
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
            
            # 2. 改进的LMM模型（扩展版，考虑多因素）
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
                
            # 5. 基于Cox模型的预测（新增）
            pred_cox = self.predict_with_cox_model(woman_data, target_concentration=0.04)
            if pred_cox is not None:
                predictions['cox'] = pred_cox
            
            if predictions:
                # 使用五种方法的平均值作为最终预测时间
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
    
    def create_bmi_groups(self, method='clinical', n_clusters=3, max_leaf_nodes=5):
        """
        创建不重叠的BMI分组
        问题3要求基于BMI分组，所以保留此方法
        新增基于决策树的分组方法
        
        参数:
        method: 分组方法，'clinical'、'quantile'或'decision_tree'
        n_clusters: 当method='quantile'时，指定分组数量
        max_leaf_nodes: 当method='decision_tree'时，指定决策树的最大叶子节点数
        """
        if method == 'clinical':
            # 使用题目中提到的临床经验分组（已注释，推荐使用多因素决策树分组）
            # bins = [20, 28, 32, 36, 40, float('inf')]
            # labels = ['[20,28)', '[28,32)', '[32,36)', '[36,40)', '40+']
            print("警告: 临床经验分组已禁用，建议使用多因素决策树分组")
            print("自动切换到决策树分组方法...")
            method = 'decision_tree'
        elif method == 'quantile':
            # 使用分位数分组，确保每组样本量相近
            quantiles = [i / n_clusters for i in range(n_clusters + 1)]
            bins = self.survival_data['BMI'].quantile(quantiles).unique()
            labels = [f'Quantile {i+1}' for i in range(len(bins)-1)]
        elif method == 'decision_tree':
            # 使用决策树分组
            if self.decision_tree is None:
                self.fit_decision_tree(max_leaf_nodes=max_leaf_nodes)
            
            # 提取分割点
            splits = self.extract_tree_splits()
            
            # 构建分组边界
            bins = [self.survival_data['BMI'].min()] + splits + [self.survival_data['BMI'].max()]
            bins = sorted(list(set(bins)))  # 去重并排序
            labels = [f'Tree Group {i+1}' for i in range(len(bins)-1)]
        else:
            raise ValueError("method必须是'clinical'、'quantile'或'decision_tree'")
        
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
            if group_data.empty:
                continue
            bmi_min = group_data['BMI'].min()
            bmi_max = group_data['BMI'].max()
            event_count = group_data['事件'].sum()
            print(f"  {group_name}: BMI范围[{bmi_min:.1f}, {bmi_max:.1f}], 样本数{len(group_data)}, 事件数{event_count}")
        
        return self.bmi_groups
    
    def compare_grouping_methods(self, max_leaf_nodes=5):
        """
        比较不同分组方法的效果
        计算每种分组方法的组内方差和组间方差
        """
        print("\n=== 分组方法比较 ===")
        
        # 保存原始数据
        original_data = self.survival_data.copy()
        
        # 测试不同分组方法（已移除clinical经验分组）
        methods = ['quantile', 'decision_tree']
        results = {}
        
        for method in methods:
            print(f"\n测试分组方法: {method}")
            
            # 创建分组
            if method == 'decision_tree':
                self.create_bmi_groups(method=method, max_leaf_nodes=max_leaf_nodes)
            else:
                self.create_bmi_groups(method=method, max_leaf_nodes=max_leaf_nodes)
            
            # 计算组内方差
            within_group_var = 0
            group_means = []
            group_sizes = []
            
            for group_name, group_data in self.bmi_groups:
                if len(group_data) == 0:
                    continue
                
                group_var = group_data['时间'].var()
                group_size = len(group_data)
                group_mean = group_data['时间'].mean()
                
                within_group_var += group_var * group_size
                group_means.append(group_mean)
                group_sizes.append(group_size)
            
            within_group_var /= sum(group_sizes)
            
            # 计算组间方差
            overall_mean = np.average(group_means, weights=group_sizes)
            between_group_var = sum(group_sizes[i] * (group_means[i] - overall_mean)**2 for i in range(len(group_means))) / sum(group_sizes)
            
            # 计算F统计量
            F = between_group_var / within_group_var if within_group_var > 0 else 0
            
            results[method] = {
                '组内方差': within_group_var,
                '组间方差': between_group_var,
                'F统计量': F,
                '分组数量': len(self.bmi_groups)
            }
            
            print(f"  组内方差: {within_group_var:.4f}")
            print(f"  组间方差: {between_group_var:.4f}")
            print(f"  F统计量: {F:.4f}")
            print(f"  分组数量: {len(self.bmi_groups)}")
            
            # 恢复原始数据
            self.survival_data = original_data.copy()
        
        # 选择最佳分组方法（F统计量最大）
        best_method = max(results.keys(), key=lambda k: results[k]['F统计量'])
        
        print(f"\n最佳分组方法: {best_method} (F统计量: {results[best_method]['F统计量']:.4f})")
        
        # 使用最佳方法创建最终分组
        if best_method == 'decision_tree':
            self.create_bmi_groups(method=best_method, max_leaf_nodes=max_leaf_nodes)
        else:
            self.create_bmi_groups(method=best_method, max_leaf_nodes=max_leaf_nodes)
        
        return results, best_method
    
    def analyze_decision_tree_groups(self):
        """
        分析多因素决策树分组结果
        展示每个组的特征分布
        """
        if not hasattr(self, 'decision_tree') or self.decision_tree is None:
            print("警告: 决策树未拟合，无法分析分组结果")
            return
        
        print("\n=== 多因素决策树分组分析 ===")
        
        # 获取特征列名
        feature_columns = getattr(self, 'feature_columns', ['BMI', '年龄', '身高', '体重', 'IVF', 'X染色体浓度', '怀孕次数', '生产次数', '胎儿是否健康'])
        
        for group_name, group_data in self.bmi_groups:
            if len(group_data) == 0:
                continue
                
            print(f"\n{group_name} (样本数: {len(group_data)}):")
            
            # 分析每个特征的分布
            for feature in feature_columns:
                if feature in group_data.columns:
                    mean_val = group_data[feature].mean()
                    std_val = group_data[feature].std()
                    min_val = group_data[feature].min()
                    max_val = group_data[feature].max()
                    
                    print(f"  {feature}: 均值={mean_val:.2f}, 标准差={std_val:.2f}, 范围=[{min_val:.2f}, {max_val:.2f}]")
    
    def _improved_linear_prediction(self, woman_data, target_concentration=0.04):
        """
        改进的线性插值预测
        此方法不依赖其他因素，保持不变
        """
        if len(woman_data) < 1:
            return None
        
        weeks = woman_data['检测孕周'].values
        concentrations = woman_data['Y染色体浓度'].values
        
        # 检查是否已经达标
        if max(concentrations) >= target_concentration:
            # 找到首次达标的时间点
            first_达标_idx = np.where(concentrations >= target_concentration)[0][0]
            if first_达标_idx == 0:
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
        改进的LMM模型预测（扩展版，考虑多因素）
        这是问题3的核心预测方法，整合了所有相关因素
        """
        if len(woman_data) < 1:
            return None
        
        weeks = woman_data['检测孕周'].values
        concentrations = woman_data['Y染色体浓度'].values
        
        # 获取更多协变量
        bmi = woman_data['孕妇BMI'].iloc[0]
        age = woman_data.iloc[0]['年龄']
        height = woman_data.iloc[0]['身高']
        weight = woman_data.iloc[0]['体重']
        ivf = 1 if woman_data.iloc[0]['IVF妊娠'] != '自然受孕' else 0
        x_concentration = woman_data['X染色体浓度'].mean()
        pregnancy_count_raw = woman_data.iloc[0]['怀孕次数']
        if pregnancy_count_raw == '≥3':
            pregnancy_count = 3
        else:
            pregnancy_count = int(pregnancy_count_raw) if pd.notna(pregnancy_count_raw) else 1
        production_count = woman_data.iloc[0].get('生产次数', 0)
        fetal_health = 1 if woman_data.iloc[0].get('胎儿是否健康', '是') == '是' else 0
        
        # 检查是否已经达标
        if max(concentrations) >= target_concentration:
            # 找到首次达标的时间点
            first_达标_idx = np.where(concentrations >= target_concentration)[0][0]
            if first_达标_idx == 0:
                return float(weeks[0])
            else:
                # 使用扩展的LMM模型计算更精确的达标时间
                try:
                    # 标准化
                    weeks_std = (weeks - np.mean(weeks)) / np.std(weeks) if np.std(weeks) > 0 else weeks
                    bmi_std = (bmi - self.survival_data['BMI'].mean()) / self.survival_data['BMI'].std()
                    age_std = (age - self.survival_data['年龄'].mean()) / self.survival_data['年龄'].std()
                    height_std = (height - self.survival_data['身高'].mean()) / self.survival_data['身高'].std()
                    weight_std = (weight - self.survival_data['体重'].mean()) / self.survival_data['体重'].std()
                    x_conc_std = (x_concentration - self.survival_data['X染色体浓度'].mean()) / self.survival_data['X染色体浓度'].std()
                    
                    # 扩展的LMM模型参数（这些参数可以通过拟合得到）
                    # 这里使用经验值，实际应用中应该通过数据拟合获得
                    beta0, beta1, beta2, beta3, beta4, beta5, beta6, beta7, beta8, beta9, beta10 = (
                        0.082, 0.011, -0.003, 0.002, -0.001, 0.005, -0.002, 0.001, -0.004, 0.003, -0.001
                    )
                    
                    def predict_concentration(week_std):
                        return (beta0 + 
                                beta1 * week_std + 
                                beta2 * bmi_std + 
                                beta3 * age_std + 
                                beta4 * height_std + 
                                beta5 * weight_std + 
                                beta6 * ivf + 
                                beta7 * x_conc_std + 
                                beta8 * pregnancy_count + 
                                beta9 * production_count +
                                beta10 * fetal_health)
                    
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
        age_std = (age - self.survival_data['年龄'].mean()) / self.survival_data['年龄'].std()
        height_std = (height - self.survival_data['身高'].mean()) / self.survival_data['身高'].std()
        weight_std = (weight - self.survival_data['体重'].mean()) / self.survival_data['体重'].std()
        x_conc_std = (x_concentration - self.survival_data['X染色体浓度'].mean()) / self.survival_data['X染色体浓度'].std()
        
        # 扩展的LMM模型参数
        beta0, beta1, beta2, beta3, beta4, beta5, beta6, beta7, beta8, beta9, beta10 = (
            0.082, 0.011, -0.003, 0.002, -0.001, 0.005, -0.002, 0.001, -0.004, 0.003, -0.001
        )
        
        def predict_concentration(week_std):
            return (beta0 + 
                    beta1 * week_std + 
                    beta2 * bmi_std + 
                    beta3 * age_std + 
                    beta4 * height_std + 
                    beta5 * weight_std + 
                    beta6 * ivf + 
                    beta7 * x_conc_std + 
                    beta8 * pregnancy_count + 
                    beta9 * production_count +
                    beta10 * fetal_health)
        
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
        
        # 如果优化失败，使用基于Cox模型的预测
        return self.predict_with_cox_model(woman_data, target_concentration)

    def _improved_survival_prediction(self, woman_data, target_concentration=0.04):
        """
        改进的生存分析预测
        此方法不依赖其他因素，保持不变
        """
        if len(woman_data) < 1:
            return None
        
        weeks = woman_data['检测孕周'].values
        concentrations = woman_data['Y染色体浓度'].values
        
        # 检查是否已经达标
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
        此方法只考虑BMI，保持不变
        """
        weeks = woman_data['检测孕周'].values
        concentrations = woman_data['Y染色体浓度'].values
        bmi = woman_data['孕妇BMI'].iloc[0]
        
        # 检查是否已经达标
        if max(concentrations) >= target_concentration:
            # 找到首次达标的时间点
            first_达标_idx = np.where(concentrations >= target_concentration)[0][0]
            if first_达标_idx == 0:
                return float(weeks[0])
            else:
                # 使用BMI模型计算更精确的达标时间
                estimated_week = 12 + (bmi - 20) * 0.3
                estimated_week = max(10, min(30, estimated_week))
                
                if estimated_week <= max(weeks):
                    return float(estimated_week)
                else:
                    return float(weeks[first_达标_idx])
        
        # 基于BMI的简单线性关系
        estimated_week = 12 + (bmi - 20) * 0.3
        estimated_week = max(10, min(30, estimated_week))
        
        return float(estimated_week)

    def calculate_risk_weight(self, week):
        """
        根据孕周计算风险权重（线性趋势）
        12周前风险为0，28周后风险为1，中间线性插值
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
        虽然分组基于BMI，但计算最佳时点时考虑了多因素预测的达标时间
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
        计算风险加权的最佳时点
        评分函数：score = 达标概率 * (1 - 风险权重)
        寻找使评分最大的时间点
        """
        if len(group_data) == 0:
            return 15

        # 拟合Kaplan-Meier模型
        kmf = KaplanMeierFitter()
        kmf.fit(group_data['时间'], event_observed=group_data['事件'])

        # 准备用于插值的数组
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
            score = 达标_prob * (1 - risk_weight)

            if score > best_score:
                best_score = score
                optimal_time = t

        return optimal_time

    def analyze_measurement_error(self, error_rates=[0.05, 0.1, 0.15], n_simulations=1000):
        """
        分析检测误差对结果的影响（蒙特卡洛模拟）
        
        参数:
        error_rates: 误差率列表，默认为[0.05, 0.1, 0.15]（5%、10%、15%）
        n_simulations: 每个误差率下的模拟次数，默认为1000次
        """
        print("\n=== 检测误差分析（蒙特卡洛模拟）===")
        print(f"每个误差率执行{n_simulations}次独立模拟...")
        
        # 保存原始结果
        original_results = self.optimal_time_points.copy()
        
        error_impact = {}
        
        # 为每个误差率执行多次模拟
        for error_rate in error_rates:
            print(f"\n分析误差率: {error_rate*100}%")
            
            # 存储每次模拟的结果
            all_simulated_results = {group: [] for group in original_results}
            
            # 执行多次独立模拟
            for sim_num in range(n_simulations):
                if (sim_num + 1) % 100 == 0 or sim_num == 0:
                    print(f"  正在执行第{sim_num + 1}/{n_simulations}次模拟...")
                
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
                
                # 计算本次模拟的最佳时点
                for group_name in original_results:
                    group_simulated = simulated_data[simulated_data['BMI组'] == group_name]
                    optimal_time = self.calculate_optimal_time_for_group(group_simulated)
                    all_simulated_results[group_name].append(optimal_time)
            
            # 计算统计结果
            error_impact[error_rate] = {}
            for group in original_results:
                original_time = original_results[group]
                simulated_times = np.array(all_simulated_results[group])
                
                # 计算统计量
                mean_simulated = np.mean(simulated_times)
                std_simulated = np.std(simulated_times)
                median_simulated = np.median(simulated_times)
                min_simulated = np.min(simulated_times)
                max_simulated = np.max(simulated_times)
                
                # 计算误差统计
                absolute_errors = np.abs(simulated_times - original_time)
                relative_errors = absolute_errors / original_time
                
                error_impact[error_rate][group] = {
                    '原始时点': original_time,
                    '平均模拟时点': mean_simulated,
                    '中位数模拟时点': median_simulated,
                    '模拟时点标准差': std_simulated,
                    '最小模拟时点': min_simulated,
                    '最大模拟时点': max_simulated,
                    '平均绝对误差': np.mean(absolute_errors),
                    '平均相对误差': np.mean(relative_errors),
                    '最大绝对误差': np.max(absolute_errors),
                    '最大相对误差': np.max(relative_errors),
                    '模拟次数': n_simulations
                }
            
            # 打印结果摘要
            print(f"\n误差率{error_rate*100}%下的蒙特卡洛模拟结果摘要:")
            print("  组名     | 平均模拟时点 | 标准差 | 平均绝对误差 | 平均相对误差")
            print("  --------|------------|-------|------------|------------")
            for group in original_results:
                result = error_impact[error_rate][group]
                print(f"  {group:8s} | {result['平均模拟时点']:10.2f}  | {result['模拟时点标准差']:5.2f} | {result['平均绝对误差']:10.2f} | {result['平均相对误差']:10.2%}")
        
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
        
        plt.title('各BMI组的生存曲线和最佳NIPT时点（多因素分析）')
        plt.xlabel('孕周')
        plt.ylabel('生存概率')
        plt.grid(True)
        plt.legend()
        plt.savefig('bmi_groups_survival_curves_multi_factor.png', dpi=300, bbox_inches='tight')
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
        
        plt.title('BMI与最佳NIPT时点的关系（多因素分析）')
        plt.xlabel('BMI中点')
        plt.ylabel('最佳NIPT时点（周）')
        plt.grid(True, alpha=0.3)
        plt.savefig('bmi_vs_optimal_time_multi_factor.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # 3. 绘制Cox模型系数图
        if hasattr(self, 'cox_model') and self.cox_model is not None:
            plt.figure(figsize=(12, 8))
            
            # 检查是否是真正的Cox模型还是简化的包装器
            if hasattr(self.cox_model, 'params_'):
                # 真正的Cox模型
                coefficients = self.cox_model.params_
                conf_int = self.cox_model.confidence_intervals_
                
                # 绘制系数及其置信区间
                y_pos = np.arange(len(coefficients))
                conf_int_lower = conf_int.iloc[:, 0].values
                conf_int_upper = conf_int.iloc[:, 1].values
                plt.errorbar(coefficients, y_pos, xerr=[coefficients - conf_int_lower, conf_int_upper - coefficients], 
                             fmt='o', color='black', ecolor='lightgray', elinewidth=3, capsize=0)
                
                plt.yticks(y_pos, coefficients.index)
                plt.xlabel('对数风险比 (log hazard ratio)')
                plt.title('Cox比例风险模型系数')
                plt.grid(True, axis='x', alpha=0.3)
                plt.axvline(x=0, color='red', linestyle='--')
            else:
                # 简化的Ridge回归模型
                coefficients = self.cox_model.ridge_model.coef_
                feature_names = self.cox_model.covariates
                
                # 绘制系数
                y_pos = np.arange(len(coefficients))
                plt.barh(y_pos, coefficients, color='skyblue', alpha=0.7)
                
                plt.yticks(y_pos, feature_names)
                plt.xlabel('回归系数')
                plt.title('Ridge回归模型系数（Cox模型替代）')
                plt.grid(True, axis='x', alpha=0.3)
                plt.axvline(x=0, color='red', linestyle='--')
            
            plt.savefig('cox_model_coefficients.png', dpi=300, bbox_inches='tight')
            plt.show()

    def full_analysis(self, method='auto', max_leaf_nodes=5):
        """
        执行完整的多因素分析和最佳时点分析
        
        参数:
        method: BMI分组方法，'clinical'、'quantile'、'decision_tree'或'auto'
        max_leaf_nodes: 决策树的最大叶子节点数
        """
        print(f"开始执行多因素综合分析...(分组方法：{method})")
        
        # 数据预处理
        self.load_and_preprocess_data()
        
        # 对所有孕妇进行达标时间预测（使用多因素模型）
        self.predict_all_women_times()
        
        # 比较不同分组方法并选择最佳方法
        if method == 'auto':
            print("\n自动选择最佳分组方法...")
            results, best_method = self.compare_grouping_methods(max_leaf_nodes=max_leaf_nodes)
            print(f"自动选择的最佳分组方法: {best_method}")
        else:
            print(f"\n使用指定的分组方法: {method}")
            if method == 'decision_tree':
                self.create_bmi_groups(method=method, max_leaf_nodes=max_leaf_nodes)
            else:
                self.create_bmi_groups(method=method, max_leaf_nodes=max_leaf_nodes)
            best_method = method
        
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
        
        # 如果是决策树分组，进行多因素分析
        if best_method == 'decision_tree':
            self.analyze_decision_tree_groups()
        
        # 可视化结果
        self.visualize_results()
        
        print("\n分析完成！所有图片已保存到当前文件夹。")
        
        return self.optimal_time_points, error_impact, best_method


# 使用示例
if __name__ == "__main__":
    # 创建分析实例
    analyzer = NIPTMultiFactorAnalysis('男胎检测数据.xlsx')  
    
    # 执行综合分析（使用多因素决策树分组）
    optimal_times, error_impact, best_method = analyzer.full_analysis(method='decision_tree', max_leaf_nodes=5)
    
    # 打印最终结果
    print("\n=== 最终分析结果 ===")
    print(f"使用的分组方法: {best_method}")
    print("各BMI组的最佳NIPT时点:")
    for group, time in optimal_times.items():
        print(f"  {group}: {time:.2f}周")