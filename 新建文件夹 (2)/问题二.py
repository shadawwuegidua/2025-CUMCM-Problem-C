# 导入必要的库
import pandas as pd
import numpy as np
import statsmodels.api as sm
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.utils import resample
import warnings
from scipy.stats import shapiro

warnings.filterwarnings('ignore')

# 设置中文字体和图像参数
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 300
plt.rcParams['font.size'] = 12

# 第1步：数据准备和预处理
print("=== 第1步：数据准备和预处理 ===")
# 读取数据
df = pd.read_excel('孕周 BMI Y染色体 全.xlsx')

# 数据清洗
# 1. 保留男胎数据（Y染色体浓度不为空）
df = df[df['Y染色体浓度'].notna()].copy()

# 2. 确保孕周数在10-25周之间
df = df[(df['检测孕周'] >= 10) & (df['检测孕周'] <= 25)].copy()

# 3. BMI分组
df['BMI_group'] = pd.cut(df['孕妇BMI'], bins=[20, 28, 32, 36, 40, float('inf')], 
                         labels=['BMI 20-28', 'BMI 28-32', 'BMI 32-36', 'BMI 36-40', 'BMI ≥40'])

# 显示数据基本信息
print(f"总样本量: {len(df)}")
print(f"孕妇数量: {df['孕妇代码'].nunique()}")
print(f"各BMI组的样本分布:")
print(df['BMI_group'].value_counts())

# 第2步：BMI分组特征分析
print("\n=== 第2步：BMI分组特征分析 ===")
# 计算各组的统计特征
group_stats = df.groupby('BMI_group').agg({
    '孕妇BMI': ['mean', 'std', 'count'],
    'Y染色体浓度': ['mean', 'std', 'min', 'max'],
    '检测孕周': ['mean', 'std', 'min', 'max']
})
print(group_stats)

# 可视化各组的Y染色体浓度分布
plt.figure(figsize=(12, 6))
sns.boxplot(x='BMI_group', y='Y染色体浓度', data=df)
plt.title('不同BMI组的Y染色体浓度分布')
plt.xlabel('BMI分组')
plt.ylabel('Y染色体浓度')
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig('不同BMI组的Y染色体浓度分布.png', dpi=300)
plt.show()

# 第3步：建立各组的Y染色体浓度预测模型
print("\n=== 第3步：建立各组的Y染色体浓度预测模型 ===")
# 为每个BMI组拟合LMM模型
group_models = {}
target_concentration = 0.04  # 目标浓度4%

for group in df['BMI_group'].unique():
    print(f"\n拟合 {group} 组的模型...")
    group_data = df[df['BMI_group'] == group].copy()
    
    # 标准化变量
    group_data['孕周数_std'] = (group_data['检测孕周'] - group_data['检测孕周'].mean()) / group_data['检测孕周'].std()
    
    # 拟合LMM模型
    model = smf.mixedlm("Y染色体浓度 ~ 孕周数_std", 
                        data=group_data, 
                        groups=group_data["孕妇代码"]).fit()
    
    group_models[group] = {
        'model': model,
        'data': group_data,
        'week_mean': group_data['检测孕周'].mean(),
        'week_std': group_data['检测孕周'].std()
    }
    
    print(model.summary())
    # 模型诊断：残差正态检验
resid_norm_p = shapiro(model.resid)[1]
print(f"残差正态检验 p-value: {resid_norm_p:.4f}")
if resid_norm_p < 0.05:
    print("警告: 残差非正态分布，可靠性计算可能偏差，建议用非参数方法。")
group_models[group]['resid_norm_p'] = resid_norm_p  # 保存以供后续使用

# 第4步：计算各组的达标时间
print("\n=== 第4步：计算各组的达标时间 ===")
target_weeks = {}

for group, model_info in group_models.items():
    model = model_info['model']
    week_mean = model_info['week_mean']
    week_std = model_info['week_std']
    
    # 获取模型参数
    params = model.params
    cov = model.cov_params()  # 使用固定效应的协方差矩阵
    
    # 计算标准化变量对应的原始变量系数
    beta1_original = params['孕周数_std'] / week_std
    
    # 解方程: β0 + β1_original * t = 0.04
    # target_week = (target_concentration - params['Intercept']) / beta1_original
    # 正确公式：外推到Y=0.04的孕周，基于组内平均周
    if beta1_original > 0:  # 确保斜率正（浓度随孕周增）
        target_week = week_mean + (target_concentration - params['Intercept']) / beta1_original
    else:
        target_week = 25  # 如果斜率非正（罕见），设上限并警告
        print(f"警告: {group}组斜率 {beta1_original:.4f} 非正，设达标周为25。")
    # 使用Delta方法计算达标时间的标准误差
    # Var(g(β)) ≈ ∇g(β)'Σ∇g(β), 其中g(β) = (0.04 - β0)/β1
    # 转换为原始变量的协方差矩阵
    var_intercept = cov.loc['Intercept', 'Intercept']
    var_week_std = cov.loc['孕周数_std', '孕周数_std']
    cov_intercept_week = cov.loc['Intercept', '孕周数_std']
    
    # 转换为原始孕周数的系数方差
    var_week_original = var_week_std / (week_std ** 2)
    cov_intercept_week_original = cov_intercept_week / week_std
    
    # 计算梯度
    grad = np.array([-1/beta1_original, -(target_concentration - params['Intercept'])/(beta1_original**2)])
    
    # 计算方差
    var_target_week = grad.T @ np.array([[var_intercept, cov_intercept_week_original], 
                                        [cov_intercept_week_original, var_week_original]]) @ grad
    
    se_target_week = np.sqrt(var_target_week)
    
    # 计算置信区间
    confidence_level = 0.95
    z_critical = stats.norm.ppf(1 - (1 - confidence_level) / 2)
    ci_lower = target_week - z_critical * se_target_week
    ci_upper = target_week + z_critical * se_target_week
    
    target_weeks[group] = {
        'target_week': target_week,
        'se': se_target_week,
        'ci_lower': ci_lower,
        'ci_upper': ci_upper
    }
    
    print(f"{group}组:")
    print(f"  Y染色体浓度达到4%的预测孕周数: {target_week:.2f}周")
    print(f"  标准误差: {se_target_week:.2f}周")
    print(f"  95%置信区间: [{ci_lower:.2f}, {ci_upper:.2f}]周")

# 第5步：计算检测可靠性
print("\n=== 第5步：计算检测可靠性 ===")
reliability_results = []

for group, week_info in target_weeks.items():
    model_info = group_models[group]
    model = model_info['model']
    target_week = week_info['target_week']
    
    # 计算在目标孕周的Y染色体浓度期望和标准差
    week_std = model_info['week_std']
    week_mean = model_info['week_mean']
    
    # 将目标孕周转换为标准化值
    target_week_std = (target_week - week_mean) / week_std
    
    # 计算期望值
    mu_target = model.params['Intercept'] + model.params['孕周数_std'] * target_week_std
    
    # 计算总标准差（随机效应+残差）
    sd_total = np.sqrt(model.scale + model.cov_re.loc['Group', 'Group'])
    
    # 计算可靠性：P(Y >= 0.04)
    # reliability = 1 - stats.norm.cdf((target_concentration - mu_target) / sd_total)
        # 如果残差正态，用norm；否则用数据百分位（非参数）
    if model_info.get('resid_norm_p', 1) >= 0.05:
        reliability = 1 - stats.norm.cdf((target_concentration - mu_target) / sd_total)
    else:
        # 非参数：组内Y >=0.04的比例（粗略近似）
        reliability = (model_info['data']['Y染色体浓度'] >= target_concentration).mean()
        print(f"警告: {group}组用非参数可靠性 {reliability:.2%}（因残差非正态）。")
    reliability_results.append({
        'BMI_group': group,
        'target_week': target_week,
        'reliability': reliability
    })
    
    print(f"{group}组在预测孕周{target_week:.2f}周的检测可靠性: {reliability:.2%}")

reliability_df = pd.DataFrame(reliability_results)

# 定义风险函数
def calculate_risk(week):
    if week <= 12:
        return 1  # 低风险
    elif week <= 27:
        return 2  # 高风险
    else:
        return 3  # 极高风险

# final_results = []

# for _, row in reliability_df.iterrows():
#     group = row['BMI_group']
#     target_week = row['target_week']
#     reliability = row['reliability']
    
#     # 如果预测孕周为负数，说明在10-25周范围内Y染色体浓度已经超过4%
#     # 这种情况下，最佳检测时点应该是10周（最早检测时间）
#     if target_week < 10:
#         print(f"\n{group}组在10-25周范围内Y染色体浓度已超过4%，建议在10周进行检测...")
#         adjusted_week = 10.0
#         adjusted_risk = calculate_risk(10)
#         adjusted_reliability = 1.0  # 假设在10周检测时可靠性为100%
#     else:
#         # 计算风险
#         risk = calculate_risk(target_week)
        
#         # 如果可靠性不足95%，需要调整检测时间
#         adjusted_week = target_week
#         adjusted_risk = risk
#         adjusted_reliability = reliability
        
#         if reliability < 0.95:
#             print(f"\n{group}组在预测孕周{target_week:.2f}周的可靠性不足95%，进行调整...")
            
#             model_info = group_models[group]
#             model = model_info['model']
#             week_mean = model_info['week_mean']
#             week_std = model_info['week_std']
            
#             # 从预测孕周开始，逐步增加孕周，直到可靠性达到95%或达到上限
#             week = max(10, target_week)  # 确保不低于10周
#             while week <= 25:  # 不超过25周的限制
#                 # 将孕周转换为标准化值
#                 week_std_val = (week - week_mean) / week_std
                
#                 # 计算期望值
#                 mu = model.params['Intercept'] + model.params['孕周数_std'] * week_std_val
                
#                 # 计算总标准差
#                 sd = np.sqrt(model.scale + model.cov_re.loc['Group', 'Group'])
                
#                 # 计算可靠性
#                 rel = 1 - stats.norm.cdf((target_concentration - mu) / sd)
                
#                 if rel >= 0.95:
#                     adjusted_week = week
#                     adjusted_risk = calculate_risk(week)
#                     adjusted_reliability = rel
#                     break
                    
#                 week += 0.1  # 每次增加0.1周
            
#             print(f"  调整后检测时点: {adjusted_week:.2f}周 (可靠性: {adjusted_reliability:.2%}, 风险等级: {adjusted_risk})")
    
#     final_results.append({
#         'BMI_group': group,
#         'BMI_range': group.split('(')[1].split(')')[0],
#         'theoretical_week': target_week,
#         'adjusted_week': adjusted_week,
#         'risk_level': adjusted_risk,
#         'reliability': adjusted_reliability
#     })

# final_df = pd.DataFrame(final_results)

# # 显示最终结果
# print("\n=== 最终结果 ===")
# print(final_df[['BMI_group', 'BMI_range', 'adjusted_week', 'risk_level', 'reliability']])
print("\n=== 第6步：确定最佳检测时点 ===")
final_results = []
target_reliability = 0.95  # 目标可靠性
increment = 0.5  # 每次增加周

for group, week_info in target_weeks.items():
    model_info = group_models[group]
    model = model_info['model']
    week_mean = model_info['week_mean']
    week_std = model_info['week_std']
    sd_total = np.sqrt(model.scale + model.cov_re.loc['Group', 'Group'])

    # 起始周：max(target_week, 10)
    start_week = max(week_info['target_week'], 10)

    # 当前周，可靠性
    current_week = start_week
    week_std_val = (current_week - week_mean) / week_std
    mu = model.params['Intercept'] + model.params['孕周数_std'] * week_std_val
    reliability = 1 - stats.norm.cdf((target_concentration - mu) / sd_total)

    # 如果可靠性<0.95，增加周直到>=0.95或>25
    while reliability < target_reliability and current_week <= 25:
        current_week += increment
        week_std_val = (current_week - week_mean) / week_std
        mu = model.params['Intercept'] + model.params['孕周数_std'] * week_std_val
        reliability = 1 - stats.norm.cdf((target_concentration - mu) / sd_total)

    # 如果>25，仍低可靠性，设25并警告
    if current_week > 25:
        current_week = 25
        print(f"{group}组在25周仍可靠性{reliability:.2%}<95%，建议进一步检查。")

    # 计算风险
    risk = calculate_risk(current_week)

    final_results.append({
        'BMI_group': group,
        'BMI_range': str(df[df['BMI_group']==group]['孕妇BMI'].min()) + '-' + str(df[df['BMI_group']==group]['孕妇BMI'].max()),  # 或用labels
        'adjusted_week': current_week,
        'risk_level': risk,
        'reliability': reliability
    })

    print(f"{group}组调整后检测时点: {current_week:.2f}周 (可靠性: {reliability:.2%}, 风险等级: {risk})")

final_df = pd.DataFrame(final_results)
print("\n=== 最终结果 ===")
print(final_df)

# 第7步：可视化结果
print("\n=== 第7步：可视化结果 ===")
# 绘制各组的最佳检测时点
plt.figure(figsize=(12, 6))

# 定义正确的分组顺序和颜色
group_order = ['BMI 20-28', 'BMI 28-32', 'BMI 32-36', 'BMI 36-40', 'BMI ≥40']
colors = ['green', 'orange', 'red', 'darkred', 'purple']
risk_labels = ['低风险', '高风险', '极高风险']

# 确保数据按正确顺序排列
final_df_ordered = final_df.set_index('BMI_group').reindex(group_order).reset_index()

for i, (_, row) in enumerate(final_df_ordered.iterrows()):
    group = row['BMI_group']
    week = row['adjusted_week']
    risk = row['risk_level']
    
    # 确保孕周数在合理范围内显示
    display_week = max(10, min(25, week)) if week < 10 else week
    
    plt.bar(group, display_week, color=colors[i], alpha=0.7, 
            label=f"{group} (风险等级: {risk_labels[int(risk)-1] if risk <= 3 else '极高风险'})")
    
    # 添加数值标签
    if week < 10:
        plt.text(i, display_week + 0.1, f"10周*", ha='center', va='bottom', 
                color='red', fontweight='bold')
    else:
        plt.text(i, display_week + 0.1, f"{week:.1f}周", ha='center', va='bottom')

# 添加风险等级参考线
plt.axhline(y=12, color='green', linestyle='--', alpha=0.5, label='12周(低风险上限)')
plt.axhline(y=27, color='red', linestyle='--', alpha=0.5, label='27周(高风险上限)')

plt.title('不同BMI组的最佳NIPT检测时点')
plt.xlabel('BMI分组')
plt.ylabel('孕周数')
plt.ylim(0, 30)
plt.legend()
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('不同BMI组的最佳NIPT检测时点.png', dpi=300)
plt.show()

# 绘制Y染色体浓度随孕周数的变化趋势
plt.figure(figsize=(14, 8))

# 定义正确的分组顺序和颜色
group_order = ['BMI 20-28', 'BMI 28-32', 'BMI 32-36', 'BMI 36-40', 'BMI ≥40']
colors = ['red', 'blue', 'orange', 'green', 'purple']

for i, group in enumerate(group_order):
    if group in df['BMI_group'].unique():
        group_data = df[df['BMI_group'] == group]
        
        # 计算每孕周的平均Y染色体浓度
        week_stats = group_data.groupby('检测孕周')['Y染色体浓度'].agg(['mean', 'std', 'count'])
        
        # 绘制平均值和误差带
        plt.plot(week_stats.index, week_stats['mean'], 'o-', linewidth=2, markersize=6, 
                color=colors[i], label=group)
        
        # 添加误差带
        plt.fill_between(week_stats.index, 
                         week_stats['mean'] - week_stats['std'], 
                         week_stats['mean'] + week_stats['std'], 
                         alpha=0.2, color=colors[i])

# 添加目标浓度线
plt.axhline(y=0.04, color='red', linestyle='--', linewidth=2, label='目标浓度(4%)')

# 添加最佳检测时点标记
for _, row in final_df.iterrows():
    group = row['BMI_group']
    week = row['adjusted_week']
    
    # 只显示合理的孕周数（10-25周）
    if 10 <= week <= 25:
        # 获取该组在最佳检测时点的预测Y染色体浓度
        model_info = group_models[group]
        model = model_info['model']
        week_mean = model_info['week_mean']
        week_std = model_info['week_std']
        
        # 将孕周转换为标准化值
        week_std_val = (week - week_mean) / week_std
        
        # 计算期望值
        mu = model.params['Intercept'] + model.params['孕周数_std'] * week_std_val
        
        plt.scatter(week, mu, color='black', s=100, marker='*', zorder=5)
        plt.text(week, mu + 0.002, f"{group}\n{week:.1f}周", ha='center', va='bottom', fontsize=9)
    elif week < 10:
        # 对于负孕周数，在10周处标记
        plt.scatter(10, 0.04, color='black', s=100, marker='*', zorder=5)
        plt.text(10, 0.04 + 0.002, f"{group}\n10周*", ha='center', va='bottom', fontsize=9, color='red')

plt.title('不同BMI组的Y染色体浓度随孕周数变化趋势')
plt.xlabel('孕周数')
plt.ylabel('Y染色体浓度')
plt.legend()
plt.grid(True, alpha=0.3)
plt.xlim(10, 25)
plt.tight_layout()
plt.savefig('不同BMI组的Y染色体浓度随孕周数变化趋势.png', dpi=300)
plt.show()

# 第8步：敏感性分析
print("\n=== 第8步：敏感性分析 ===")
# 参数变化范围
param_changes = [-0.2, -0.1, 0, 0.1, 0.2]  # 参数变化的百分比

sensitivity_results = []

for group in df['BMI_group'].unique():
    model_info = group_models[group]
    model = model_info['model']
    week_mean = model_info['week_mean']
    week_std = model_info['week_std']
    
    # 获取原始参数
    beta0 = model.params['Intercept']
    beta1_std = model.params['孕周数_std']
    beta1_original = beta1_std / week_std  # 转换为原始变量的系数
    
    for beta1_change in param_changes:
        # 调整参数
        adj_beta1_original = beta1_original * (1 + beta1_change)
        
        # 模拟检测误差：加噪声到Y，重拟合模型（重复3次平均）
        noise_std = 0.01  # 假设Y误差std=1%
        adj_target_weeks = []
        for _ in range(3):  # 多次模拟平均
            noisy_data = group_data.copy()
            noisy_data['Y染色体浓度'] += np.random.normal(0, noise_std, len(noisy_data))
            noisy_data['孕周数_std'] = (noisy_data['检测孕周'] - noisy_data['检测孕周'].mean()) / noisy_data['检测孕周'].std()
            noisy_model = smf.mixedlm("Y染色体浓度 ~ 孕周数_std", data=noisy_data, groups=noisy_data["孕妇代码"]).fit()
            noisy_beta0 = noisy_model.params['Intercept']
            noisy_beta1_std = noisy_model.params['孕周数_std']
            noisy_beta1_original = noisy_beta1_std / noisy_data['检测孕周'].std() * (1 + beta1_change)  # 结合变化
            if noisy_beta1_original > 0:
                adj_target_week = noisy_data['检测孕周'].mean() + (target_concentration - noisy_beta0) / noisy_beta1_original
            else:
                adj_target_week = 25
            adj_target_weeks.append(adj_target_week)
        adj_target_week = np.mean(adj_target_weeks)  # 平均
        print(f"{group}组 beta1变化{beta1_change} + 误差std={noise_std}: 调整达标周 {adj_target_week:.2f}")
        # 计算调整后的达标时间
        adj_target_week = (target_concentration - beta0) / adj_beta1_original
        
        # 计算风险
        risk = calculate_risk(adj_target_week)
        
        sensitivity_results.append({
            'BMI_group': group,
            'beta1_change': beta1_change,
            'target_week': adj_target_week,
            'risk': risk
        })

sensitivity_df = pd.DataFrame(sensitivity_results)

# 可视化敏感性分析结果
plt.figure(figsize=(12, 8))

# 定义正确的分组顺序和颜色
group_order = ['BMI 20-28', 'BMI 28-32', 'BMI 32-36', 'BMI 36-40', 'BMI ≥40']
colors = ['red', 'blue', 'orange', 'green', 'purple']

for i, group in enumerate(group_order):
    if group in sensitivity_df['BMI_group'].unique():
        group_data = sensitivity_df[sensitivity_df['BMI_group'] == group]
        plt.plot(group_data['beta1_change'], group_data['target_week'], 
                 marker='o', linewidth=2, markersize=8, color=colors[i], label=group)

plt.xlabel('β1变化率')
plt.ylabel('达标时间(周)')
plt.title('敏感性分析：β1变化对达标时间的影响')
plt.legend()
plt.grid(True, alpha=0.3)
plt.axhline(y=12, color='green', linestyle='--', alpha=0.5, label='12周(低风险上限)')
plt.axhline(y=27, color='red', linestyle='--', alpha=0.5, label='27周(高风险上限)')
plt.tight_layout()
plt.savefig('敏感性分析.png', dpi=300)
plt.show()

# 第9步：Bootstrap验证
print("\n=== 第9步：Bootstrap验证 ===")
n_iterations = 500  # Bootstrap迭代次数
bootstrap_results = {group: [] for group in df['BMI_group'].unique()}

for group in df['BMI_group'].unique():
    print(f"\n对{group}组进行Bootstrap验证...")
    group_data = df[df['BMI_group'] == group].copy()
    
    for i in range(n_iterations):
        # 重采样
        boot_sample = resample(group_data, replace=True)
        
        try:
            # 拟合模型
            week_mean = boot_sample['检测孕周'].mean()
            week_std = boot_sample['检测孕周'].std()
            boot_sample['孕周数_std'] = (boot_sample['检测孕周'] - week_mean) / week_std
            
            model = smf.mixedlm("Y染色体浓度 ~ 孕周数_std", 
                                data=boot_sample, 
                                groups=boot_sample["孕妇代码"]).fit()
            
            # 计算达标时间
            beta0 = model.params['Intercept']
            beta1_std = model.params['孕周数_std']
            beta1_original = beta1_std / week_std
            
            target_week = (target_concentration - beta0) / beta1_original
            
            # 如果预测孕周为负数或小于10周，说明在10-25周范围内Y染色体浓度已经超过4%
            # 这种情况下，最佳检测时点应该是10周（最早检测时间）
            if target_week < 10:
                target_week = 10.0
                
            bootstrap_results[group].append(target_week)
        except:
            # 如果模型拟合失败，跳过这次迭代
            continue
    
    # 计算Bootstrap置信区间
    if bootstrap_results[group]:
        lower = np.percentile(bootstrap_results[group], 2.5)
        upper = np.percentile(bootstrap_results[group], 97.5)
        mean_week = np.mean(bootstrap_results[group])
        
        print(f"  Bootstrap平均达标时间: {mean_week:.2f}周")
        print(f"  Bootstrap 95%置信区间: [{lower:.2f}, {upper:.2f}]周")

# 第10步：保存结果
print("\n=== 第10步：保存结果 ===")
# 保存最终结果到Excel
final_df.to_excel('问题2_最佳NIPT检测时点结果.xlsx', index=False)
print("最终结果已保存到 '问题2_最佳NIPT检测时点结果.xlsx'")

# 保存处理后的数据
df.to_excel('问题2_处理后的数据.xlsx', index=False)
print("处理后的数据已保存到 '问题2_处理后的数据.xlsx'")

print("\n问题2分析完成!")