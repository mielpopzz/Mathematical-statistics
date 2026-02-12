import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

# Устанавливаем seed для воспроизводимости
np.random.seed(67)

# Функция для оптимального количества бинов (правило Фридмана-Диакониса)
def optimal_bins(data):
    q75, q25 = np.percentile(data, [75, 25])
    iqr = q75 - q25
    if iqr == 0:  # если IQR = 0 (например, для дискретных распределений)
        return int(np.sqrt(len(data)))
    bin_width = 2 * iqr * len(data) ** (-1/3)
    bins = int((data.max() - data.min()) / bin_width)
    return max(5, min(bins, 50))  # ограничиваем количество бинов

# Функции плотности для теоретических кривых
def theoretical_pdfs(x, dist_name):
    if dist_name == 'Нормальное N(0,1)':
        return stats.norm.pdf(x, 0, 1)
    elif dist_name == 'Коши C(0,1)':
        return stats.cauchy.pdf(x, 0, 1)
    elif dist_name == 'Лапласа L(0, 1/√2)':
        return stats.laplace.pdf(x, 0, 1/np.sqrt(2))
    elif dist_name == 'Пуассона P(10)':
        return stats.poisson.pmf(np.round(x).astype(int), 10)
    elif dist_name == 'Равномерное U(-√3, √3)':
        return stats.uniform.pdf(x, -np.sqrt(3), 2*np.sqrt(3))

# Параметры
sample_sizes = [10, 100, 1000]
distributions = {
    'Нормальное N(0,1)': {'generator': lambda n: np.random.normal(0, 1, n)},
    'Коши C(0,1)': {'generator': lambda n: np.random.standard_cauchy(n)},
    'Лапласа L(0, 1/√2)': {'generator': lambda n: np.random.laplace(0, 1/np.sqrt(2), n)},
    'Пуассона P(10)': {'generator': lambda n: np.random.poisson(10, n)},
    'Равномерное U(-√3, √3)': {'generator': lambda n: np.random.uniform(-np.sqrt(3), np.sqrt(3), n)}
}

# Создаем отдельные фигуры для каждого распределения
for dist_name, dist_params in distributions.items():
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(f'Распределение: {dist_name}', fontsize=16, fontweight='bold')
    
    for i, n in enumerate(sample_sizes):
        # Генерируем выборку
        data = dist_params['generator'](n)
        
        # Для распределения Коши ограничиваем диапазон для визуализации
        if dist_name == 'Коши C(0,1)':
            data = data[(data > -10) & (data < 10)]
        
        # Оптимальное количество бинов
        bins = optimal_bins(data)
        
        # Строим гистограмму
        ax = axes[i]
        
        if dist_name == 'Пуассона P(10)':
            # Для Пуассона используем целочисленные бины
            unique_values = np.unique(data)
            bins = len(unique_values) if len(unique_values) < 20 else 20
            ax.hist(data, bins=bins, density=True, alpha=0.7, color='skyblue', 
                    edgecolor='black', label=f'Выборка n={n}')
            
            # Теоретическая PMF для Пуассона
            x = np.arange(max(0, int(data.min())-1), min(25, int(data.max())+2))
            y = theoretical_pdfs(x, dist_name)
            ax.stem(x, y, linefmt='r-', markerfmt='ro', basefmt=' ', 
                   label='Теоретическая PMF')
        else:
            ax.hist(data, bins=bins, density=True, alpha=0.7, color='skyblue', 
                    edgecolor='black', label=f'Выборка n={n}')
            
            # Теоретическая PDF
            if dist_name == 'Равномерное U(-√3, √3)':
                x = np.linspace(-2, 2, 1000)
            else:
                x = np.linspace(data.min(), data.max(), 1000)
            y = theoretical_pdfs(x, dist_name)
            ax.plot(x, y, 'r-', linewidth=2.5, label='Теоретическая PDF')
        
        # Настройки графика
        ax.set_title(f'Объём выборки: n = {n}', fontsize=12)
        ax.set_xlabel('x', fontsize=11)
        ax.set_ylabel('Плотность', fontsize=11)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        
        # Добавляем информацию о количестве бинов
        ax.text(0.02, 0.98, f'Бинов: {bins}', transform=ax.transAxes, 
                fontsize=9, verticalalignment='top', 
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    plt.tight_layout()
    plt.show()

# Дополнительно: сводный график для сравнения распределений при n=1000
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
fig.suptitle('Сравнение всех распределений (n = 1000)', fontsize=16, fontweight='bold')
axes = axes.flatten()

for i, (dist_name, dist_params) in enumerate(distributions.items()):
    # Генерируем выборку n=1000
    data = dist_params['generator'](1000)
    
    # Для распределения Коши ограничиваем диапазон
    if dist_name == 'Коши C(0,1)':
        data = data[(data > -10) & (data < 10)]
    
    # Оптимальное количество бинов
    bins = optimal_bins(data)
    
    # Строим гистограмму
    ax = axes[i]
    
    if dist_name == 'Пуассона P(10)':
        # Для Пуассона используем целочисленные бины
        unique_values = np.unique(data)
        bins = len(unique_values) if len(unique_values) < 20 else 20
        ax.hist(data, bins=bins, density=True, alpha=0.7, color='skyblue', 
                edgecolor='black', label='Выборка n=1000')
        
        # Теоретическая PMF
        x = np.arange(0, 25)
        y = theoretical_pdfs(x, dist_name)
        ax.stem(x, y, linefmt='r-', markerfmt='ro', basefmt=' ', 
               label='Теоретическая PMF')
        ax.set_xlim(-1, 25)
    else:
        ax.hist(data, bins=bins, density=True, alpha=0.7, color='skyblue', 
                edgecolor='black', label='Выборка n=1000')
        
        # Теоретическая PDF
        if dist_name == 'Равномерное U(-√3, √3)':
            x = np.linspace(-2, 2, 1000)
        else:
            x = np.linspace(-4, 4, 1000)
        y = theoretical_pdfs(x, dist_name)
        ax.plot(x, y, 'r-', linewidth=2.5, label='Теоретическая PDF')
    
    ax.set_title(dist_name, fontsize=12)
    ax.set_xlabel('x', fontsize=11)
    ax.set_ylabel('Плотность', fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.text(0.02, 0.98, f'Бинов: {bins}', transform=ax.transAxes, 
            fontsize=9, verticalalignment='top', 
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

# Убираем пустой подграфик
axes[-1].axis('off')

plt.tight_layout()
plt.show()