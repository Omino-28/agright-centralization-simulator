import pandas as pd
import matplotlib.pyplot as plt

# CSVファイルの読み込み
policy_df = pd.read_csv('outputs/realized_Policy.csv')
schedule_df = pd.read_csv('outputs/realized_Schedule.csv')

# グラフの作成
plt.figure(figsize=(10, 6))

# 折れ線グラフをプロット
plt.plot(policy_df['PI_1'], policy_df['Robustness'], marker='o', label='Policy', linewidth=2)
plt.plot(schedule_df['PI_1'], schedule_df['Robustness'], marker='s', label='Schedule', linewidth=2)

# グラフの設定
plt.xlabel('Sunny Rate (PI_1)', fontsize=12)
plt.ylabel('Robustness', fontsize=12)
plt.ylim(0, 2.0)
plt.title('Robustness vs Sunny Rate', fontsize=14)
plt.legend(fontsize=10)
plt.grid(True, alpha=0.3)

# グラフを保存
plt.savefig('outputs/robustness_plot.png', dpi=300, bbox_inches='tight')
print('グラフを outputs/robustness_plot.png に保存しました')

# グラフを表示
plt.show()
