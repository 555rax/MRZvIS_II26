import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette('husl')

a, b, c, d = 1.0, 0.30, 0.5, 0.70
k = np.arange(200)
x = a * np.cos(b * k) + c * np.sin(d * k)
train_size = int(0.7 * 200)
x_train_raw = x[:train_size]
x_test_raw = x[train_size:]
x_min = x_train_raw.min()
x_max = x_train_raw.max()
x_train_norm = (x_train_raw - x_min) / (x_max - x_min)
x_test_norm = (x_test_raw - x_min) / (x_max - x_min)

print(f"x_min(train) = {x_min:.4f}")
print(f"x_max(train) = {x_max:.4f}")
print(f"x_min(test) = {x_test_raw.min():.4f}")
print(f"x_max(test) = {x_test_raw.max():.4f}")
print(f"Нормированный тест: [{x_test_norm.min():.4f}; {x_test_norm.max():.4f}]")


def make_windows(data, p):
    X, y = [], []
    for i in range(len(data) - p):
        X.append(data[i:i + p])
        y.append(data[i + p])
    return np.array(X), np.array(y).reshape(-1, 1)


class SimpleMLP:
    def __init__(self, p, N, lr, seed=42):
        np.random.seed(seed)
        self.W1 = np.random.uniform(-0.1, 0.1, (p, N))
        self.b1 = np.random.uniform(-0.1, 0.1, (1, N))
        self.W2 = np.random.uniform(-0.1, 0.1, (N, 1))
        self.b2 = np.random.uniform(-0.1, 0.1, (1, 1))
        self.lr = lr

    def forward(self, X):
        self.Z1 = np.dot(X, self.W1) + self.b1
        self.A1 = 1.0 / (1.0 + np.exp(-self.Z1))
        self.Z2 = np.dot(self.A1, self.W2) + self.b2
        return self.Z2

    def backward(self, X, y):
        dZ2 = self.Z2 - y
        dW2 = np.dot(self.A1.T, dZ2)
        db2 = np.sum(dZ2, axis=0, keepdims=True)
        dA1 = np.dot(dZ2, self.W2.T)
        dZ1 = dA1 * self.A1 * (1 - self.A1)
        dW1 = np.dot(X.T, dZ1)
        db1 = np.sum(dZ1, axis=0, keepdims=True)

        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2
        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1

    def train(self, X, y, max_epochs=20000, target_loss=1e-4):
        losses = []
        m = X.shape[0]
        for epoch in range(max_epochs):
            indices = np.random.permutation(m)
            epoch_loss = 0
            for i in indices:
                xi = X[i:i + 1]
                yi = y[i:i + 1]
                y_pred = self.forward(xi)
                loss = np.mean((yi - y_pred) ** 2)
                epoch_loss += loss
                self.backward(xi, yi)
            epoch_loss /= m
            losses.append(epoch_loss)
            if epoch_loss < target_loss:
                break
        return losses

    def predict(self, X):
        return self.forward(X)


def format_metric(name, val):
    match name:
        case "MSE":
            return f"{val:.6f}"
        case "RMSE":
            return f"{val:.6f}"
        case "MAPE":
            return f"{val:.2f}%"
        case _:
            return str(val)


p_default = 6
N_default = 4
lr = 0.1

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(k[:train_size], x_train_raw, label='Обучающая выборка (70%)', color='blue')
ax.plot(k[train_size:], x_test_raw, label='Тестовая выборка (30%)', color='orange')
ax.axvline(x=train_size, color='red', linestyle='--', label='Граница train/test')
ax.set_title('Временной ряд варианта 1 с границей train/test')
ax.set_xlabel('k')
ax.set_ylabel('x(k)')
ax.legend()
plt.show()

X_train, y_train = make_windows(x_train_norm, p_default)
X_test_windows = []
y_test_windows = []
test_data_combined = np.concatenate([x_train_norm[-p_default:], x_test_norm])
for i in range(len(test_data_combined) - p_default):
    X_test_windows.append(test_data_combined[i:i + p_default])
    y_test_windows.append(test_data_combined[i + p_default])
X_test = np.array(X_test_windows)
y_test = np.array(y_test_windows).reshape(-1, 1)

model = SimpleMLP(p_default, N_default, lr)
losses = model.train(X_train, y_train)
y_pred_train = model.predict(X_train)
y_pred_test = model.predict(X_test)

mse_train = np.mean((y_train - y_pred_train) ** 2)
rmse_train = np.sqrt(mse_train)
mape_train = np.mean(np.abs((y_train - y_pred_train) / (y_train + 1e-8))) * 100

mse_test = np.mean((y_test - y_pred_test) ** 2)
rmse_test = np.sqrt(mse_test)
mape_test = np.mean(np.abs((y_test - y_pred_test) / (y_test + 1e-8))) * 100

metrics_df = pd.DataFrame({
    'Метрика': ['MSE', 'RMSE', 'MAPE'],
    'Обучающая выборка': [format_metric('MSE', mse_train), format_metric('RMSE', rmse_train),
                          format_metric('MAPE', mape_train)],
    'Тестовая выборка': [format_metric('MSE', mse_test), format_metric('RMSE', rmse_test),
                         format_metric('MAPE', mape_test)]
})
print("Таблица 1: Метрики базового эксперимента (p=6, N=4)")
print(metrics_df.to_string(index=False))

fig, axes = plt.subplots(2, 2, figsize=(15, 10))

axes[0, 0].plot(k[:train_size], x_train_raw, label='Обучающая выборка', color='blue')
axes[0, 0].plot(k[train_size:], x_test_raw, label='Тестовая выборка', color='orange')
axes[0, 0].axvline(x=train_size, color='red', linestyle='--', label='Граница раздела')
axes[0, 0].set_title('Исходный временной ряд')
axes[0, 0].set_xlabel('k')
axes[0, 0].set_ylabel('x(k)')
axes[0, 0].legend()

axes[0, 1].plot(losses, color='purple')
axes[0, 1].set_yscale('log')
axes[0, 1].set_title('Сходимость (MSE от эпохи)')
axes[0, 1].set_xlabel('Эпоха')
axes[0, 1].set_ylabel('MSE (лог. шкала)')

y_pred_train_orig = y_pred_train * (x_max - x_min) + x_min
y_pred_test_orig = y_pred_test * (x_max - x_min) + x_min

axes[1, 0].plot(k[p_default:train_size], y_train * (x_max - x_min) + x_min, label='Факт Train')
axes[1, 0].plot(k[p_default:train_size], y_pred_train_orig, label='Прогноз Train', linestyle='--')
axes[1, 0].plot(k[train_size:], y_test * (x_max - x_min) + x_min, label='Факт Test')
axes[1, 0].plot(k[train_size:], y_pred_test_orig, label='Прогноз Test', linestyle='--')
axes[1, 0].set_title('Одношаговый прогноз (p=6, N=4)')
axes[1, 0].set_xlabel('k')
axes[1, 0].set_ylabel('x(k)')
axes[1, 0].legend()

axes[1, 1].scatter(y_test * (x_max - x_min) + x_min, y_pred_test_orig, alpha=0.7, color='teal')
axes[1, 1].plot([x_min, x_max], [x_min, x_max], 'r--', label='Идеальный прогноз y=x')
axes[1, 1].set_title('Диаграмма рассеяния (Тест)')
axes[1, 1].set_xlabel('Эталон x(k)')
axes[1, 1].set_ylabel('Прогноз')
axes[1, 1].legend()

plt.tight_layout()
plt.show()

p_values = [2, 4, 6, 12, 24]
p_mse_results = []
for p in p_values:
    mses = []
    for run in range(5):
        X_tr, y_tr = make_windows(x_train_norm, p)
        X_te_w = []
        y_te_w = []
        test_data = np.concatenate([x_train_norm[-p:], x_test_norm])
        for i in range(len(test_data) - p):
            X_te_w.append(test_data[i:i + p])
            y_te_w.append(test_data[i + p])
        X_te = np.array(X_te_w)
        y_te = np.array(y_te_w).reshape(-1, 1)
        m = SimpleMLP(p, N_default, lr, seed=run)
        m.train(X_tr, y_tr)
        preds = m.predict(X_te)
        mses.append(np.mean((y_te - preds) ** 2))
    p_mse_results.append(mses)

p_table = pd.DataFrame({
    'p': p_values,
    'Среднее MSE': [np.mean(m) for m in p_mse_results],
    'Стандартное отклонение': [np.std(m) for m in p_mse_results],
    'Разброс (min-max)': [f"{min(m):.4f} - {max(m):.4f}" for m in p_mse_results]
})
print("\nТаблица 2: Исследование размера окна p (N=4, 5 запусков)")
print(p_table.to_string(index=False))

fig, ax = plt.subplots(figsize=(10, 5))
sns.boxplot(data=p_mse_results, ax=ax)
ax.set_xticks(range(len(p_values)))
ax.set_xticklabels(p_values)
ax.set_title('Влияние размера окна p на MSE (5 запусков)')
ax.set_xlabel('Размер окна p')
ax.set_ylabel('MSE на тестовой выборке')
plt.show()

N_values = [1, 2, 4, 8, 16]
N_mse_results = []
for N in N_values:
    mses = []
    for run in range(3):
        X_tr, y_tr = make_windows(x_train_norm, p_default)
        X_te_w = []
        y_te_w = []
        test_data = np.concatenate([x_train_norm[-p_default:], x_test_norm])
        for i in range(len(test_data) - p_default):
            X_te_w.append(test_data[i:i + p_default])
            y_te_w.append(test_data[i + p_default])
        X_te = np.array(X_te_w)
        y_te = np.array(y_te_w).reshape(-1, 1)
        m = SimpleMLP(p_default, N, lr, seed=run)
        m.train(X_tr, y_tr)
        preds = m.predict(X_te)
        mses.append(np.mean((y_te - preds) ** 2))
    N_mse_results.append(mses)

N_table = pd.DataFrame({
    'N': N_values,
    'Среднее MSE': [np.mean(m) for m in N_mse_results],
    'Стандартное отклонение': [np.std(m) for m in N_mse_results],
    'Разброс (min-max)': [f"{min(m):.4f} - {max(m):.4f}" for m in N_mse_results]
})
print("\nТаблица 3: Исследование числа скрытых нейронов N (p=6, 3 запуска)")
print(N_table.to_string(index=False))

fig, ax = plt.subplots(figsize=(10, 5))
sns.boxplot(data=N_mse_results, ax=ax)
ax.set_xticks(range(len(N_values)))
ax.set_xticklabels(N_values)
ax.set_title('Влияние числа скрытых нейронов N на MSE (3 запуска)')
ax.set_xlabel('Число скрытых нейронов N')
ax.set_ylabel('MSE на тестовой выборке')
plt.show()

current_seq = x_train_norm[-p_default:].tolist()
recursive_preds = []
for i in range(30):
    input_seq = np.array(current_seq[-p_default:]).reshape(1, -1)
    pred = model.predict(input_seq)[0, 0]
    recursive_preds.append(pred)
    current_seq.append(pred)

recursive_preds = np.array(recursive_preds) * (x_max - x_min) + x_min
actual_future = x_test_raw[:30]
errors = np.abs(recursive_preds - actual_future) / (x_max - x_min) * 100

fig, axes = plt.subplots(1, 2, figsize=(15, 5))
axes[0].plot(range(1, 31), actual_future, label='Факт', marker='o', color='blue')
axes[0].plot(range(1, 31), recursive_preds, label='Рекурсивный прогноз', marker='x', color='red')
axes[0].set_title('Многошаговый прогноз на 30 шагов (p=6, N=4)')
axes[0].set_xlabel('Шаг прогноза')
axes[0].set_ylabel('Значение x(k)')
axes[0].legend()

axes[1].plot(range(1, 31), errors, color='crimson', marker='o')
axes[1].axhline(y=5, color='black', linestyle='--', label='5% порог ошибки')
axes[1].fill_between(range(1, 31), 0, errors, alpha=0.2, color='crimson')
axes[1].set_title('Рост абсолютной ошибки')
axes[1].set_xlabel('Шаг прогноза')
axes[1].set_ylabel('Ошибка (%)')
axes[1].legend()

plt.tight_layout()
plt.show()

print("\nРучной расчет одного шага (сеть 3-2-1)")
W11, W12 = 0.75, -0.20
W21, W22 = 0.30, 0.75
W31, W32 = -0.10, 0.40
b1, b2 = 0.10, -0.10
W_out1, W_out2 = 0.50, -3.00
b_out = 0.20
x_in = np.array([0.2, 0.5, 0.8])
d_target = 0.6
eta = 0.1

z1 = W11 * x_in[0] + W21 * x_in[1] + W31 * x_in[2] + b1
h1 = 1 / (1 + np.exp(-z1))
z2 = W12 * x_in[0] + W22 * x_in[1] + W32 * x_in[2] + b2
h2 = 1 / (1 + np.exp(-z2))
y_out = W_out1 * h1 + W_out2 * h2 + b_out
delta = y_out - d_target
loss = 0.5 * delta ** 2

print(f"Forward: z1={z1:.4f}, h1={h1:.4f}, z2={z2:.4f}, h2={h2:.4f}, y={y_out:.4f}, delta={delta:.4f}, loss={loss:.4f}")

dW_out1 = delta * h1
dW_out2 = delta * h2
db_out = delta

d_h1 = delta * W_out1
d_z1 = d_h1 * h1 * (1 - h1)
d_h2 = delta * W_out2
d_z2 = d_h2 * h2 * (1 - h2)

dW11 = d_z1 * x_in[0]
dW21 = d_z1 * x_in[1]
dW31 = d_z1 * x_in[2]
db1 = d_z1

dW12 = d_z2 * x_in[0]
dW22 = d_z2 * x_in[1]
dW32 = d_z2 * x_in[2]
db2 = d_z2

print(f"Gradients: dW11={dW11:.4f}, dW21={dW21:.4f}, dW31={dW31:.4f}, db1={db1:.4f}")
print(f"Gradients: dW12={dW12:.4f}, dW22={dW22:.4f}, dW32={dW32:.4f}, db2={db2:.4f}")
print(f"Gradients: dW_out1={dW_out1:.4f}, dW_out2={dW_out2:.4f}, db_out={db_out:.4f}")

W11_new = W11 - eta * dW11
W21_new = W21 - eta * dW21
W31_new = W31 - eta * dW31
b1_new = b1 - eta * db1

W12_new = W12 - eta * dW12
W22_new = W22 - eta * dW22
W32_new = W32 - eta * dW32
b2_new = b2 - eta * db2

W_out1_new = W_out1 - eta * dW_out1
W_out2_new = W_out2 - eta * dW_out2
b_out_new = b_out - eta * db_out

update_table = pd.DataFrame({
    'Вес': ['W11', 'W12', 'W21', 'W22', 'W31', 'W32', 'b1', 'b2', 'W_out1', 'W_out2', 'b_out'],
    'Было': [W11, W12, W21, W22, W31, W32, b1, b2, W_out1, W_out2, b_out],
    'Градиент': [dW11, dW12, dW21, dW22, dW31, dW32, db1, db2, dW_out1, dW_out2, db_out],
    'Стало': [W11_new, W12_new, W21_new, W22_new, W31_new, W32_new, b1_new, b2_new, W_out1_new, W_out2_new, b_out_new]
})
print("\nТаблица обновления весов:")
print(update_table.to_string(index=False))

print("\nРежим функционирования")
try:
    p_input = int(input("Введите размер окна p: "))
    seq_input = input(f"Введите {p_input} последовательных значения через пробел: ")
    seq_vals = np.array([float(v) for v in seq_input.split()])

    if len(seq_vals) != p_input:
        print("Ошибка: количество введенных значений не совпадает с p.")
    else:
        seq_norm = (seq_vals - x_min) / (x_max - x_min)
        pred_norm = model.predict(seq_norm.reshape(1, -1))[0, 0]
        pred_orig = pred_norm * (x_max - x_min) + x_min

        print(f"Нормализованные входы: {np.round(seq_norm, 4)}")
        print(f"Прогноз в нормализованной шкале: {pred_norm:.4f}")
        print(f"Прогноз в исходной шкале: {pred_orig:.4f}")

        actual_str = input("Введите истинное значение x(k) (или нажмите Enter для пропуска): ")
        if actual_str.strip():
            actual_val = float(actual_str)
            abs_error = np.abs(actual_val - pred_orig)
            print(f"Истинное значение: {actual_val:.4f}")
            print(f"Абсолютная ошибка: {abs_error:.4f}")
except Exception as e:
    print(f"Режим функционирования прерван: {e}")