import pandas as pd
import matplotlib.pyplot as plt

# CSVファイルの読み込み
policy_df = pd.read_csv('outputs/expected_Policy.csv')
schedule_df = pd.read_csv('outputs/expected_Schedule.csv')

# グラフの作成
plt.figure(figsize=(10, 6))

# 折れ線グラフをプロット
plt.plot(policy_df['PI_1'], policy_df['Optimality'], marker='o', label='Policy', linewidth=2)
plt.plot(schedule_df['PI_1'], schedule_df['Optimality'], marker='s', label='Schedule', linewidth=2)

# グラフの設定
plt.xlabel('Sunny Rate (PI_1)', fontsize=12)
plt.ylabel('Optimality', fontsize=12)
plt.title('Optimality vs Sunny Rate', fontsize=14)
plt.ylim(0, 12000)
plt.legend(fontsize=10)    
plt.grid(True, alpha=0.3)

# グラフを保存
plt.savefig('outputs/optimality_plot.png', dpi=300, bbox_inches='tight')
print('グラフを outputs/optimality_plot.png に保存しました')

# グラフを表示
plt.show()
