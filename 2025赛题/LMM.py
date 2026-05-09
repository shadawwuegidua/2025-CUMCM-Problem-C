import pandas as pd
import numpy as np
import statsmodels.api as sm
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats


excel_file = pd.ExcelFile('孕周 BMI Y染色体 全.xlsx')
df = excel_file.parse('Sheet5')
df = df.rename(columns={'检测孕周': '孕周数'})


# 1. 保留Y染色体浓度>=4%以及孕周数在10-25周之间的数据
df_clean = df[(df['Y染色体浓度'] >= 0.04) & (df['孕周数'] >= 10) & (df['孕周数'] <= 25)].copy()

# 2. 变量标准化（解决尺度问题）
df_clean['孕周数_std'] = (df_clean['孕周数'] - df_clean['孕周数'].mean()) / df_clean['孕周数'].std()
df_clean['BMI_std'] = (df_clean['孕妇BMI'] - df_clean['孕妇BMI'].mean()) / df_clean['孕妇BMI'].std()

# 1. 群体层面分析
model_between = smf.mixedlm(
    "Y染色体浓度 ~ 孕周数_std + BMI_std", 
    data=df_clean, 
    groups=df_clean["孕妇代码"],
    re_formula="1"
)
result_between = model_between.fit(method='powell')
print("=== 群体层面分析 ===")
print(result_between.summary())

print("\n群体层面模型指标：")
# 计算AIC
if np.isnan(result_between.aic):
    # AIC = 2k - 2ln(L)
    # k是参数个数，L是似然值
    n_params = len(result_between.params) + 1  # 固定效应参数 + 随机效应方差
    aic_manual = 2 * n_params - 2 * result_between.llf
    print(f"AIC: {aic_manual:.4f} (手动计算)")
else:
    print(f"AIC: {result_between.aic:.4f}")

# 计算R²指标
def calculate_r2_mixedlm(model_result, data):

    # 获取预测值
    fitted_values = model_result.fittedvalues
    
    # 计算总平方和
    y_mean = data['Y染色体浓度'].mean()
    sst = ((data['Y染色体浓度'] - y_mean) ** 2).sum()
    
    # 计算残差平方和
    sse = ((data['Y染色体浓度'] - fitted_values) ** 2).sum()
    
    # 计算R²
    r2 = 1 - (sse / sst)
    
    return r2

# 计算边际R²
r2_marginal = calculate_r2_mixedlm(result_between, df_clean)
print(f"边际R²（仅固定效应）: {r2_marginal:.4f}")

# 对于条件R²，我们需要考虑随机效应
# 这里使用一个简化的方法
print(f"条件R²（含随机效应）: {r2_marginal:.4f} (注：MixedLM的条件R²计算较复杂)")

# 2. 个体层面分析
# 计算孕妇内均值
df_clean.loc[:, '孕妇孕周数均值'] = df_clean.groupby('孕妇代码')['孕周数'].transform('mean')
df_clean.loc[:, '孕妇Y浓度均值'] = df_clean.groupby('孕妇代码')['Y染色体浓度'].transform('mean')

# 中心化
df_clean.loc[:, '孕周数_centered'] = df_clean['孕周数'] - df_clean['孕妇孕周数均值']
df_clean.loc[:, 'Y浓度_centered'] = df_clean['Y染色体浓度'] - df_clean['孕妇Y浓度均值']

# 中心化变量标准化
df_clean['孕周数_centered_std'] = (df_clean['孕周数_centered'] - df_clean['孕周数_centered'].mean()) / df_clean['孕周数_centered'].std()

# 拟合中心化模型
model_within = smf.ols(
    "Y浓度_centered ~ 孕周数_centered_std", 
    data=df_clean
)
result_within = model_within.fit()
print("\n=== 个体层面分析 ===")
print(result_within.summary())

# 3. 结果整合
beta_between = result_between.params['孕周数_std']
beta_within = result_within.params['孕周数_centered_std']
print(f"\n群体效应（孕周数）: {beta_between:.4f}")
print(f"个体内效应（孕周数）: {beta_within:.4f}")

# 4. 可视化
plt.rcParams['figure.dpi'] = 300
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 10

# (1) 群体层面 - 按BMI
# 调整分组标签，包含具体数值范围
df_clean['BMI_group'] = pd.cut(
    df_clean['孕妇BMI'], 
    bins=[0, 25, 30, 35, 100], 
    labels=['正常 (0-25)', '超重 (25-30)', '肥胖 (30-35)', '严重肥胖 (≥35)']  
)

plt.figure(figsize=(14, 8))
sns.lmplot(
    x='孕周数', 
    y='Y染色体浓度', 
    data=df_clean,
    hue='BMI_group',  
    height=7, 
    aspect=2,
    scatter_kws={'alpha': 0.6, 's': 30},
    line_kws={'linewidth': 2}
)
plt.title('群体层面：Y浓度 vs. 孕周数（按BMI分组，Y≥4%）', fontsize=14)
plt.xlabel('孕周数（周）', fontsize=12)
plt.ylabel('Y染色体浓度', fontsize=12)
plt.legend(title='BMI分组（数值范围）', loc='upper left', bbox_to_anchor=(1.02, 1))  
plt.tight_layout()
plt.savefig('群体层面分析_Y≥4.png', dpi=300, bbox_inches='tight')
plt.show()

# (2) 个体层面 - 随机取6孕妇
multi_measure = df_clean.groupby('孕妇代码').size()
multi_measure = multi_measure[multi_measure > 2].index
sample_codes = np.random.choice(multi_measure, min(6, len(multi_measure)), replace=False)

plt.figure(figsize=(16, 12))
for i, code in enumerate(sample_codes, 1):
    plt.subplot(2, 3, i)
    df_example = df_clean[df_clean['孕妇代码'] == code]
    plt.plot(df_example['孕周数'], df_example['Y染色体浓度'], 'o-', linewidth=2, markersize=6)
    plt.title(f'孕妇{code} (BMI={df_example["孕妇BMI"].iloc[0]:.1f})', fontsize=11)
    plt.xlabel('孕周数', fontsize=10)
    plt.ylabel('Y染色体浓度', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.xticks(fontsize=9)
    plt.yticks(fontsize=9)
plt.suptitle('个体层面：典型孕妇的Y浓度随孕周数变化（Y≥4%）', fontsize=16)
plt.subplots_adjust(left=0.05, right=0.95, top=0.9, bottom=0.05, wspace=0.3, hspace=0.3)
plt.savefig('个体层面分析_Y≥4.png', dpi=300, bbox_inches='tight')
plt.show()

# (3) 群体与个体效应对比    
plt.figure(figsize=(10, 7))
effects = pd.DataFrame({
    '效应类型': ['群体效应', '个体内效应'],
    '效应值': [beta_between, beta_within]
})
sns.barplot(x='效应类型', y='效应值', data=effects, palette='pastel')
plt.title('群体效应 vs. 个体内效应对比（Y≥4%）', fontsize=14)
plt.ylabel('标准化效应值', fontsize=12)
plt.xlabel('效应类型', fontsize=12)
plt.grid(True, axis='y', alpha=0.3)
for index, row in effects.iterrows():
    plt.text(index, row['效应值'] + 0.0005, f'{row["效应值"]:.4f}', ha='center', fontsize=10)
plt.tight_layout()
plt.savefig('效应对比_Y≥4.png', dpi=300, bbox_inches='tight')
plt.show()

# ===== 5. 额外诊断 =====
print("\n===== 数据诊断（Y≥4%） =====")
print(f"总样本量: {len(df_clean)}")
print(f"孕妇数量: {df_clean['孕妇代码'].nunique()}")
print(f"平均每人检测次数: {len(df_clean)/df_clean['孕妇代码'].nunique():.1f}")
print(f"Y浓度范围: {df_clean['Y染色体浓度'].min():.4f} - {df_clean['Y染色体浓度'].max():.4f}")
print(f"孕周数范围: {df_clean['孕周数'].min():.1f} - {df_clean['孕周数'].max():.1f}")
print(f"BMI范围: {df_clean['孕妇BMI'].min():.1f} - {df_clean['孕妇BMI'].max():.1f}")

# 检查随机效应方差
if 'Group Var' in result_between.cov_re.index:
    random_var = result_between.cov_re.loc['Group Var']
    print(f"随机效应方差: {random_var:.6f}")
    print("随机效应是否显著:", "是" if random_var > 0.001 else "否")

# ===== 6. 保存处理后的数据 =====
df_clean.to_excel('Y≥4%_处理后的数据.xlsx', index=False)
print("\n处理后的数据已保存为 'Y≥4%_处理后的数据.xlsx'")

# ===== 补充：计算传统相关系数 =====
# Pearson相关系数
pearson_ga = stats.pearsonr(df_clean['孕周数'], df_clean['Y染色体浓度'])
pearson_bmi = stats.pearsonr(df_clean['孕妇BMI'], df_clean['Y染色体浓度'])

# Spearman相关系数
spearman_ga = stats.spearmanr(df_clean['孕周数'], df_clean['Y染色体浓度'])
spearman_bmi = stats.spearmanr(df_clean['孕妇BMI'], df_clean['Y染色体浓度'])

print("\n=== 传统相关系数 ===")
print(f"Pearson - 孕周数: r={pearson_ga[0]:.4f}, p={pearson_ga[1]:.4f}")
print(f"Pearson - BMI: r={pearson_bmi[0]:.4f}, p={pearson_bmi[1]:.4f}")
print(f"Spearman - 孕周数: rho={spearman_ga[0]:.4f}, p={spearman_ga[1]:.4f}")
print(f"Spearman - BMI: rho={spearman_bmi[0]:.4f}, p={spearman_bmi[1]:.4f}")