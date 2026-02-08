import pandas as pd
import io

# 尝试使用不同的编码读取 CSV 文件
def read_csv_with_fallback_encoding(file_path):
    encodings = ['utf-8', 'GBK', 'ISO-8859-1', 'ISO-8859-15', 'Windows-1252']
    for encoding in encodings:
        try:
            with open(file_path, 'rb') as f:
                data = f.read()
            return pd.read_csv(io.StringIO(data.decode(encoding)), encoding=encoding)
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError("No suitable encoding found for the file.")

# 读取 CSV 文件
file_path = 'dateset/1.csv'
df = read_csv_with_fallback_encoding(file_path)

# 假设第一列是时间，后面的列是您需要计算相关系数的数据列
data = df.iloc[:, 1:]  # 选择第一列以后的所有列作为数据

# 计算相关系数矩阵
correlation_matrix = data.corr()

# 将相关系数矩阵另存为新的CSV文件，指定UTF-8编码
correlation_matrix.to_csv('1_correlation index.csv', encoding='utf-8')

print("相关系数矩阵已保存")