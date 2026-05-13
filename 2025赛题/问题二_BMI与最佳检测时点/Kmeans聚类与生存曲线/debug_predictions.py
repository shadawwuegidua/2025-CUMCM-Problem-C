import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 设置中文字体
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

def debug_prediction_failures():
    """
    调试预测失败的原因
    """
    # 读取数据
    df = pd.read_excel('孕周 BMI Y染色体 全.xlsx')
    df_male = df.dropna(subset=['Y染色体浓度'])
    
    # 找到未达标的孕妇
    grouped = df_male.groupby('孕妇代码')
    达标时间_dict = {}
    
    for code, group in grouped:
        group_sorted = group.sort_values('检测孕周')
        达标_row = group_sorted[group_sorted['Y染色体浓度'] >= 0.04]
        if not 达标_row.empty:
            达标时间_dict[code] = 达标_row.iloc[0]['检测孕周']
        else:
            达标时间_dict[code] = None
    
    # 获取所有男胎孕妇代码
    all_male_codes = df_male['孕妇代码'].unique()
    valid_codes = [code for code, time in 达标时间_dict.items() if time is not None]
    missing_codes = set(all_male_codes) - set(valid_codes)
    
    print(f"未达标孕妇数量: {len(missing_codes)}")
    print(f"未达标孕妇代码: {missing_codes}")
    
    # 分析每个未达标孕妇的数据
    for code in missing_codes:
        print(f"\n=== 分析孕妇 {code} ===")
        woman_data = df_male[df_male['孕妇代码'] == code].sort_values('检测孕周')
        
        print(f"数据点数: {len(woman_data)}")
        print("检测数据:")
        for _, row in woman_data.iterrows():
            print(f"  孕周: {row['检测孕周']:.1f}, Y染色体浓度: {row['Y染色体浓度']:.4f}")
        
        # 分析线性插值可行性
        weeks = woman_data['检测孕周'].values
        concentrations = woman_data['Y染色体浓度'].values
        
        print(f"\n线性插值分析:")
        print(f"  数据点数: {len(weeks)}")
        print(f"  浓度范围: {concentrations.min():.4f} - {concentrations.max():.4f}")
        print(f"  是否有上升趋势: {concentrations[-1] > concentrations[0]}")
        
        if len(weeks) >= 2:
            concentration_changes = np.diff(concentrations)
            week_changes = np.diff(weeks)
            growth_rate = np.mean(concentration_changes) / np.mean(week_changes) if np.mean(week_changes) > 0 else 0
            print(f"  平均增长率: {growth_rate:.6f}")
            
            # 预测达到4%需要的时间
            if growth_rate > 0:
                current_week = weeks[-1]
                current_conc = concentrations[-1]
                time_to_target = (0.04 - current_conc) / growth_rate
                predicted_week = current_week + time_to_target
                print(f"  预测达标时间: {predicted_week:.2f}周")
            else:
                print(f"  无法预测（增长率为0或负）")
        
        # 绘制该孕妇的数据趋势
        plt.figure(figsize=(8, 5))
        plt.plot(weeks, concentrations, 'bo-', label=f'孕妇 {code}')
        plt.axhline(y=0.04, color='r', linestyle='--', label='目标浓度 4%')
        plt.xlabel('孕周')
        plt.ylabel('Y染色体浓度')
        plt.title(f'孕妇 {code} 的Y染色体浓度变化')
        plt.legend()
        plt.grid(True)
        plt.show()

if __name__ == "__main__":
    debug_prediction_failures()
