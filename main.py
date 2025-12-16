import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn import preprocessing
from sklearn.decomposition import PCA, KernelPCA, SparsePCA, FactorAnalysis
from sklearn.metrics import mean_squared_error


# Загрузка данных
df = pd.read_csv('glass.csv')
var_names = list(df.columns)
labels = df.to_numpy()[:, -1]
data = df.to_numpy()[:, :-1]


# Нормировка данных
data = preprocessing.minmax_scale(data)
print("\n")


# Диаграммы рассеяния
fig, axs = plt.subplots(2, 4, figsize=(16, 8))

for i in range(data.shape[1] - 1):
    axs[i // 4, i % 4].scatter(data[:, i], data[:, i + 1], c=labels, cmap='hsv', s=20, alpha=0.7)
    axs[i // 4, i % 4].set_xlabel(var_names[i])
    axs[i // 4, i % 4].set_ylabel(var_names[i + 1])

plt.tight_layout()
plt.show()


# Метод главных компонент

# Понижение размерности до 2
pca = PCA(n_components=2)
pca_data = pca.fit_transform(data)

# Вывод объясненной дисперсии и собственных чисел
print("Объясненная дисперсия (в %):")
for i, var in enumerate(pca.explained_variance_ratio_):
    print(f"  Компонента {i + 1}: {var * 100:.2f}%")
print(f"Суммарная объясненная дисперсия: {sum(pca.explained_variance_ratio_) * 100:.2f}%")
print(f"Собственные числа: {pca.singular_values_}")

# Диаграмма рассеяния после PCA
plt.figure(figsize=(8, 6))
scatter = plt.scatter(pca_data[:, 0], pca_data[:, 1], c=labels, cmap='hsv', s=30, alpha=0.8)
plt.xlabel('Первая главная компонента')
plt.ylabel('Вторая главная компонента')
plt.title('PCA: Проекция данных на первые две главные компоненты')
plt.colorbar(scatter, label='Класс')
plt.grid(True, alpha=0.3)
plt.show()

# Анализ результатов
print("Первые две главные компоненты объясняют",
      f"{sum(pca.explained_variance_ratio_) * 100:.2f}%",
      "дисперсии данных.")

# Определение количества компонент для 85% дисперсии
print("\nОпределение количества компонент для 85% дисперсии:")
pca_full = PCA()
pca_full.fit(data)

explained_variance_ratio_cumsum = np.cumsum(pca_full.explained_variance_ratio_)
n_components_85 = np.argmax(explained_variance_ratio_cumsum >= 0.85) + 1

print(f"Количество компонент для 85% дисперсии: {n_components_85}")
print("Объясненная дисперсия по компонентам:")
for i, var in enumerate(explained_variance_ratio_cumsum):
    print(f"  {i + 1} компонент: {var * 100:.2f}%")

# Восстановление данных и сравнение
print("\nВосстановление данных и сравнение с исходными:")
pca_n = PCA(n_components=n_components_85)
pca_n.fit(data)
transformed = pca_n.transform(data)
restored = pca_n.inverse_transform(transformed)

mse = mean_squared_error(data, restored)
print(f"Среднеквадратичная ошибка восстановления: {mse:.6f}")
print(f"Относительная ошибка: {(mse / np.var(data)) * 100:.2f}%")

# Исследование различных параметров svd_solver
print("\nИсследование различных параметров svd_solver:")
solvers = ['auto', 'full', 'arpack', 'randomized']
for solver in solvers:
    try:
        pca_test = PCA(n_components=2, svd_solver=solver)
        pca_test.fit(data)
        print(f"  {solver}: объясненная дисперсия = {sum(pca_test.explained_variance_ratio_) * 100:.2f}%")
    except Exception as e:
        print(f"  {solver}: ошибка - {str(e)}")


# Модификации метода главных компонент

# KernelPCA
kernels = ['linear', 'poly', 'rbf', 'sigmoid', 'cosine']

# Визуализация для разных ядер
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
kernels_to_plot = ['linear', 'poly', 'rbf', 'sigmoid', 'cosine']

for idx, kernel in enumerate(kernels_to_plot):
    if idx < 6:
        try:
            kpca = KernelPCA(n_components=2, kernel=kernel, fit_inverse_transform=True)
            kpca_data = kpca.fit_transform(data)

            ax = axes[idx // 3, idx % 3]
            scatter = ax.scatter(kpca_data[:, 0], kpca_data[:, 1], c=labels, cmap='hsv', s=20, alpha=0.7)
            ax.set_title(f'KernelPCA: {kernel}')
            ax.grid(True, alpha=0.3)
        except:
            pass

plt.tight_layout()
plt.show()

# SparsePCA
sparse_pca = SparsePCA(n_components=2, random_state=42)
sparse_pca_data = sparse_pca.fit_transform(data)

plt.figure(figsize=(8, 6))
scatter = plt.scatter(sparse_pca_data[:, 0], sparse_pca_data[:, 1], c=labels, cmap='hsv', s=30, alpha=0.8)
plt.xlabel('Первая разреженная компонента')
plt.ylabel('Вторая разреженная компонента')
plt.title('SparsePCA: Проекция данных')
plt.colorbar(scatter, label='Класс')
plt.grid(True, alpha=0.3)
plt.show()


# Факторный анализ

# Факторный анализ
fa = FactorAnalysis(n_components=2, random_state=42)
fa_data = fa.fit_transform(data)

# Сравнение с PCA
plt.figure(figsize=(12, 5))

# PCA
plt.subplot(1, 2, 1)
scatter1 = plt.scatter(pca_data[:, 0], pca_data[:, 1], c=labels, cmap='hsv', s=30, alpha=0.8)
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.title('PCA')
plt.colorbar(scatter1, label='Класс')
plt.grid(True, alpha=0.3)

# Factor Analysis
plt.subplot(1, 2, 2)
scatter2 = plt.scatter(fa_data[:, 0], fa_data[:, 1], c=labels, cmap='hsv', s=30, alpha=0.8)
plt.xlabel('Factor 1')
plt.ylabel('Factor 2')
plt.title('Factor Analysis')
plt.colorbar(scatter2, label='Класс')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()