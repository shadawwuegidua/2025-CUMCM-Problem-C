import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pygam import LinearGAM, s
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm

# ===== 1. 数据准备 =====
# 读取已清洗的数据
df_clean = pd.read_excel('Y≥4%_处理后的数据.xlsx')

# 聚合数据（每个孕妇取均值）以消除重复测量影响
df_agg = df_clean.groupby('孕妇代码').agg({
    '孕周数': 'mean',
    '孕妇BMI': 'mean',
    'Y染色体浓度': 'mean'
}).reset_index()

print(f"聚合后数据: {len(df_agg)}个孕妇")
print(f"孕周数范围: {df_agg['孕周数'].min():.1f} - {df_agg['孕周数'].max():.1f}")
print(f"BMI范围: {df_agg['孕妇BMI'].min():.1f} - {df_agg['孕妇BMI'].max():.1f}")
print(f"Y染色体浓度范围: {df_agg['Y染色体浓度'].min():.6f} - {df_agg['Y染色体浓度'].max():.6f}")
print(f"Y染色体浓度均值: {df_agg['Y染色体浓度'].mean():.6f}")
print(f"Y染色体浓度标准差: {df_agg['Y染色体浓度'].std():.6f}")

# ===== 2. GAM模型构建 =====
# 准备特征和目标变量
X = df_agg[['孕周数', '孕妇BMI']].values
y = df_agg['Y染色体浓度'].values

# 对Y染色体浓度进行对数变换（如果数据都是正数）
if (y > 0).all():
    y_log = np.log(y)
    print("对Y染色体浓度进行对数变换")
else:
    y_log = y
    print("Y染色体浓度包含非正值，不进行对数变换")

# 标准化数据（GAM对尺度敏感）
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 构建GAM模型 - 使用更合适的参数
# 使用样条函数（spline）拟合非线性关系，调整参数以降低AIC
gam = LinearGAM(
    s(0, n_splines=10, spline_order=3, lam=0.1) + s(1, n_splines=10, spline_order=3, lam=0.1),  
    max_iter=200,
    tol=1e-6,
    verbose=True
)

# 拟合模型
gam.fit(X_scaled, y_log)

# ===== 3. 模型评估 =====
print("\n=== GAM模型摘要 ===")
print(f"模型解释力 (R²): {gam.score(X_scaled, y_log):.4f}")
print(f"AIC: {gam.statistics_['AIC']:.2f}")
print(f"GCV: {gam.statistics_['GCV']:.2f}")
if gam.statistics_['UBRE'] is not None:
    print(f"UBRE: {gam.statistics_['UBRE']:.2f}")
else:
    print("UBRE: 不可用")
print(f"有效自由度: {gam.statistics_['edof']:.2f}")
print(f"尺度参数: {gam.statistics_['scale']:.6f}")
print(f"对数似然: {gam.statistics_['loglikelihood']:.2f}")
# 检查可用的统计信息
print(f"可用的统计信息: {list(gam.statistics_.keys())}")
if 'iterations' in gam.statistics_:
    print(f"迭代次数: {gam.statistics_['iterations']}")
else:
    print("迭代次数信息不可用")

# 获取模型摘要（类似R的summary）
print("\n=== 参数估计 ===")
print("孕周数样条函数参数:")
print(gam.terms[0].get_params())
print("\nBMI样条函数参数:")
print(gam.terms[1].get_params())

# ===== 4. 可视化 =====
plt.rcParams['figure.dpi'] = 300
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# (1) 偏依赖图（Partial Dependence Plots）
plt.figure(figsize=(15, 6))

# 孕周数的偏依赖图
plt.subplot(1, 2, 1)
XX = gam.generate_X_grid(term=0)
partial_dep = gam.partial_dependence(term=0, X=XX)
plt.plot(XX[:, 0], partial_dep, 'b-', linewidth=2)
# 使用prediction_intervals方法获取置信区间
intervals = gam.prediction_intervals(XX, width=0.95)
plt.fill_between(
    XX[:, 0], 
    intervals[:, 0],
    intervals[:, 1],
    alpha=0.2, color='blue'
)
plt.title('孕周数对Y浓度的偏依赖图', fontsize=14)
plt.xlabel('孕周数（周）', fontsize=12)
plt.ylabel('偏依赖值', fontsize=12)
plt.grid(True, alpha=0.3)

# BMI的偏依赖图
plt.subplot(1, 2, 2)
XX = gam.generate_X_grid(term=1)
partial_dep = gam.partial_dependence(term=1, X=XX)
plt.plot(XX[:, 1], partial_dep, 'r-', linewidth=2)
# 使用prediction_intervals方法获取置信区间
intervals = gam.prediction_intervals(XX, width=0.95)
plt.fill_between(
    XX[:, 1], 
    intervals[:, 0],
    intervals[:, 1],
    alpha=0.2, color='red'
)
plt.title('BMI对Y浓度的偏依赖图', fontsize=14)
plt.xlabel('BMI', fontsize=12)
plt.ylabel('偏依赖值', fontsize=12)
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('GAM偏依赖图.png', dpi=300, bbox_inches='tight')
plt.show()

# (2) 3D表面图（孕周数、BMI与Y浓度的关系）
from mpl_toolkits.mplot3d import Axes3D

fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(111, projection='3d')

# 创建网格
x = np.linspace(df_agg['孕周数'].min(), df_agg['孕周数'].max(), 50)
y_bmi = np.linspace(df_agg['孕妇BMI'].min(), df_agg['孕妇BMI'].max(), 50)
X_grid, Y_grid = np.meshgrid(x, y_bmi)

# 预测Y浓度
Z_grid = gam.predict(scaler.transform(np.c_[X_grid.ravel(), Y_grid.ravel()]))
Z_grid = Z_grid.reshape(X_grid.shape)

# 绘制表面
surf = ax.plot_surface(X_grid, Y_grid, Z_grid, cmap='viridis', alpha=0.8, linewidth=0, antialiased=True)

# 添加数据点
ax.scatter(df_agg['孕周数'], df_agg['孕妇BMI'], df_agg['Y染色体浓度'], 
           c='red', s=20, alpha=0.6, edgecolors='w')

ax.set_xlabel('孕周数（周）', fontsize=12)
ax.set_ylabel('BMI', fontsize=12)
ax.set_zlabel('Y染色体浓度', fontsize=12)
ax.set_title('GAM预测：孕周数、BMI与Y浓度的3D关系', fontsize=14)

# 调整视角
ax.view_init(elev=30, azim=45)
plt.savefig('GAM_3D关系图.png', dpi=300, bbox_inches='tight')
plt.show()

# (3) 实际值 vs 预测值对比
plt.figure(figsize=(10, 6))
y_pred_log = gam.predict(X_scaled)

# 如果使用了对数变换，需要转换回原始尺度
if (y > 0).all():
    y_pred = np.exp(y_pred_log)
    plt.scatter(y, y_pred, alpha=0.6, s=30)
    plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', linewidth=2)
    plt.title('GAM模型：实际值 vs 预测值（对数变换后）', fontsize=14)
    plt.xlabel('实际Y浓度', fontsize=12)
    plt.ylabel('预测Y浓度', fontsize=12)
else:
    plt.scatter(y, y_pred_log, alpha=0.6, s=30)
    plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', linewidth=2)
    plt.title('GAM模型：实际值 vs 预测值', fontsize=14)
    plt.xlabel('实际Y浓度', fontsize=12)
    plt.ylabel('预测Y浓度', fontsize=12)

plt.grid(True, alpha=0.3)

# 添加R²标签
r2 = gam.score(X_scaled, y_log)
plt.text(0.05, 0.95, f'R² = {r2:.3f}', transform=plt.gca().transAxes, 
         bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

plt.tight_layout()
plt.savefig('GAM实际vs预测.png', dpi=300, bbox_inches='tight')
plt.show()

# ===== 5. 与线性模型对比 =====
# 构建线性回归模型
X_with_const = sm.add_constant(X_scaled)  # 添加截距
linear_model = sm.OLS(y_log, X_with_const).fit()

# 比较模型性能
print("\n=== 模型性能对比 ===")
print(f"线性模型 R²: {linear_model.rsquared:.4f}")
print(f"GAM模型 R²: {gam.score(X_scaled, y_log):.4f}")
print(f"线性模型 AIC: {linear_model.aic:.2f}")
print(f"GAM模型 AIC: {gam.statistics_['AIC']:.2f}")

# ===== 6. 保存结果 =====
# 保存预测结果
y_pred_log = gam.predict(X_scaled)
if (y > 0).all():
    df_agg['Y浓度预测'] = np.exp(y_pred_log)
    df_agg['残差'] = df_agg['Y染色体浓度'] - df_agg['Y浓度预测']
else:
    df_agg['Y浓度预测'] = y_pred_log
    df_agg['残差'] = df_agg['Y染色体浓度'] - df_agg['Y浓度预测']

# 保存到Excel
df_agg.to_excel('GAM分析结果.xlsx', index=False)
print("\nGAM分析结果已保存为 'GAM分析结果.xlsx'")

# ===== 7. 残差分析 =====
plt.figure(figsize=(12, 5))

# 残差 vs 拟合值
plt.subplot(1, 2, 1)
plt.scatter(df_agg['Y浓度预测'], df_agg['残差'], alpha=0.6)
plt.axhline(y=0, color='r', linestyle='--')
plt.title('残差 vs 拟合值', fontsize=12)
plt.xlabel('拟合值', fontsize=10)
plt.ylabel('残差', fontsize=10)
plt.grid(True, alpha=0.3)

# Q-Q图
plt.subplot(1, 2, 2)
sm.qqplot(df_agg['残差'], line='s', ax=plt.gca())
plt.title('残差Q-Q图', fontsize=12)
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('GAM残差分析.png', dpi=300, bbox_inches='tight')
plt.show()