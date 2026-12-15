import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

np.random.seed(42)
plt.style.use('seaborn-v0_8-darkgrid')


class LetterGenerator:
    def __init__(self):
        self.A = np.array([
            [0, 1, 1, 1, 0], [1, 0, 0, 0, 1], [1, 0, 0, 0, 1], [1, 1, 1, 1, 1], [1, 0, 0, 0, 1], [1, 0, 0, 0, 1],
            [1, 0, 0, 0, 1]
        ])
        self.B = np.array([
            [1, 1, 1, 1, 0], [1, 0, 0, 0, 1], [1, 0, 0, 0, 1], [1, 1, 1, 1, 0], [1, 0, 0, 0, 1], [1, 0, 0, 0, 1],
            [1, 1, 1, 1, 0]
        ])
        self.V = np.array([
            [1, 0, 0, 0, 1], [1, 0, 0, 0, 1], [1, 0, 0, 0, 1], [0, 1, 0, 1, 0], [0, 1, 0, 1, 0], [0, 0, 1, 0, 0],
            [0, 0, 1, 0, 0]
        ])

    def add_noise(self, matrix, noise_level):
        noisy = matrix.copy()
        pixels = np.argwhere(matrix == 0)
        pixels_1 = np.argwhere(matrix == 1)
        flip_0_to_1 = np.random.choice(len(pixels), noise_level // 2, replace=False) if len(
            pixels) >= noise_level // 2 else np.arange(len(pixels))
        flip_1_to_0 = np.random.choice(len(pixels_1), noise_level // 2, replace=False) if len(
            pixels_1) >= noise_level // 2 else np.arange(len(pixels_1))
        for idx in flip_0_to_1:
            noisy[pixels[idx][0], pixels[idx][1]] = 1
        for idx in flip_1_to_0:
            noisy[pixels_1[idx][0], pixels_1[idx][1]] = 0
        return noisy

    def get_dataset(self):
        X_train, y_train = [], []
        X_test, y_test = [], []
        classes = [self.A, self.B, self.V]
        for class_idx, base_matrix in enumerate(classes):
            for i in range(10):
                noise = np.random.randint(0, 3)
                example = self.add_noise(base_matrix, noise)
                if i < 7:
                    X_train.append(example.flatten())
                    y_train.append(class_idx)
                else:
                    X_test.append(example.flatten())
                    y_test.append(class_idx)
        return np.array(X_train), np.array(y_train), np.array(X_test), np.array(y_test)


def one_hot(y, num_classes=3):
    return np.eye(num_classes)[y]


def softmax(z):
    exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)


def cross_entropy(y_true, y_pred):
    return -np.sum(y_true * np.log(y_pred + 1e-8)) / y_true.shape[0]


def hamming_distance(x1, x2):
    return np.sum(x1 != x2)


class MLP:
    def __init__(self, input_size, hidden_size, output_size, lr=0.1):
        self.W1 = np.random.uniform(-0.1, 0.1, (input_size, hidden_size))
        self.b1 = np.random.uniform(-0.1, 0.1, (1, hidden_size))
        self.W2 = np.random.uniform(-0.1, 0.1, (hidden_size, output_size))
        self.b2 = np.random.uniform(-0.1, 0.1, (1, output_size))
        self.lr = lr

    def forward(self, X):
        self.Z1 = np.dot(X, self.W1) + self.b1
        self.A1 = 1 / (1 + np.exp(-self.Z1))
        self.Z2 = np.dot(self.A1, self.W2) + self.b2
        self.A2 = softmax(self.Z2)
        return self.A2

    def backward(self, X, y_true_onehot):
        m = X.shape[0]
        dZ2 = self.A2 - y_true_onehot
        dW2 = np.dot(self.A1.T, dZ2) / m
        db2 = np.sum(dZ2, axis=0, keepdims=True) / m
        dA1 = np.dot(dZ2, self.W2.T)
        dZ1 = dA1 * self.A1 * (1 - self.A1)
        dW1 = np.dot(X.T, dZ1) / m
        db1 = np.sum(dZ1, axis=0, keepdims=True) / m

        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1
        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2

    def train(self, X, y, epochs=5000, target_mse=0.05):
        losses = []
        for epoch in range(epochs):
            indices = np.random.permutation(X.shape[0])
            X_shuffled = X[indices]
            y_shuffled = y[indices]
            y_onehot = one_hot(y_shuffled)

            epoch_loss = 0
            for i in range(X_shuffled.shape[0]):
                xi = X_shuffled[i:i + 1]
                yi = y_onehot[i:i + 1]
                pred = self.forward(xi)
                epoch_loss += np.mean((pred - yi) ** 2)
                self.backward(xi, yi)

            avg_mse = epoch_loss / X_shuffled.shape[0]
            losses.append(avg_mse)
            if avg_mse <= target_mse:
                break
        return losses

    def predict(self, X):
        return self.forward(X)


def get_confusion_matrix(y_true, y_pred):
    cm = np.zeros((3, 3), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def evaluate_model(model, X, y):
    preds = model.predict(X)
    y_pred = np.argmax(preds, axis=1)
    acc = np.mean(y_pred == y)
    return acc, y_pred, preds


def plot_dataset():
    gen = LetterGenerator()
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    classes = [gen.A, gen.B, gen.V]
    names = ['А', 'Б', 'В']
    for i, (ax, c, name) in enumerate(zip(axes, classes, names)):
        ax.imshow(c, cmap='Greys', vmin=0, vmax=1)
        ax.set_title(f'Буква {name}')
        ax.set_xticks([])
        ax.set_yticks([])
    plt.tight_layout()
    plt.show()


def plot_confusion(cm, title):
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['А', 'Б', 'В'], yticklabels=['А', 'Б', 'В'])
    plt.title(title)
    plt.xlabel('Предсказано')
    plt.ylabel('Истинно')
    plt.show()


def plot_weights(model):
    fig, axes = plt.subplots(1, model.W1.shape[1], figsize=(15, 4))
    for i in range(model.W1.shape[1]):
        w = model.W1[:, i].reshape(7, 5)
        w_norm = (w - w.min()) / (w.max() - w.min() + 1e-8)
        ax = axes[i] if model.W1.shape[1] > 1 else axes
        sns.heatmap(w_norm, annot=w, fmt='.2f', cmap='coolwarm', ax=ax, cbar=False)
        ax.set_title(f'Нейрон {i + 1}')
        ax.set_xticks([])
        ax.set_yticks([])
    plt.tight_layout()
    plt.show()


def plot_unsure_examples(X, y, probs, num_examples=3):
    max_probs = np.max(probs, axis=1)
    unsure_idx = np.argsort(max_probs)[:num_examples]
    fig, axes = plt.subplots(1, num_examples, figsize=(15, 5))
    for i, idx in enumerate(unsure_idx):
        img = X[idx].reshape(7, 5)
        ax = axes[i] if num_examples > 1 else axes
        ax.imshow(img, cmap='Greys', vmin=0, vmax=1)
        ax.set_title(
            f'Истина: {["А", "Б", "В"][y[idx]]}\nПрогноз: {["А", "Б", "В"][np.argmax(probs[idx])]}\nУверенность: {max_probs[idx]:.2f}')
        ax.set_xticks([])
        ax.set_yticks([])
    plt.tight_layout()
    plt.show()


def plot_alien(img, probs, threshold=0.6):
    plt.figure(figsize=(5, 5))
    plt.imshow(img, cmap='Greys', vmin=0, vmax=1)
    max_prob = np.max(probs)
    pred_class = np.argmax(probs)
    if max_prob < threshold:
        title = f'Отказ (чужой)\nМакс. вер-ть: {max_prob:.2f} < {threshold}'
    else:
        title = f'Класс: {["А", "Б", "В"][pred_class]}\nВер-ть: {max_prob:.2f}'
    plt.title(title)
    plt.xticks([])
    plt.yticks([])
    plt.show()


def manual_calculation():
    print("РУЧНОЙ РАСЧЕТ (Сеть 3-2-1, Вариант 1)")
    X = np.array([0.2, 0.5, 0.8])
    d = 0.6
    V = 1
    W11, W12 = 0.05 * V, -0.2
    W21, W22 = 0.3, 0.05 * V
    W31, W32 = -0.1, 0.4
    b1, b2 = 0.1, 0.1
    W_out1, W_out2 = 0.5, -0.2 * V
    b_out = 0.2
    eta = 0.1

    z1 = W11 * X[0] + W21 * X[1] + W31 * X[2] + b1
    h1 = 1 / (1 + np.exp(-z1))
    z2 = W12 * X[0] + W22 * X[1] + W32 * X[2] + b2
    h2 = 1 / (1 + np.exp(-z2))
    y = W_out1 * h1 + W_out2 * h2 + b_out
    delta = y - d
    loss = 0.5 * delta ** 2

    print(f"Forward: z1={z1:.4f}, h1={h1:.4f}, z2={z2:.4f}, h2={h2:.4f}, y={y:.4f}, delta={delta:.4f}, loss={loss:.4f}")

    dW_out1 = delta * h1
    dW_out2 = delta * h2
    db_out = delta

    dh1 = delta * W_out1
    dz1 = dh1 * h1 * (1 - h1)
    dh2 = delta * W_out2
    dz2 = dh2 * h2 * (1 - h2)

    dW11 = dz1 * X[0]
    dW21 = dz1 * X[1]
    dW31 = dz1 * X[2]
    db1 = dz1
    dW12 = dz2 * X[0]
    dW22 = dz2 * X[1]
    dW32 = dz2 * X[2]
    db2 = dz2

    print(f"Gradients: dW11={dW11:.4f}, dW21={dW21:.4f}, dW31={dW31:.4f}, db1={db1:.4f}")
    print(f"Gradients: dW12={dW12:.4f}, dW22={dW22:.4f}, dW32={dW32:.4f}, db2={db2:.4f}")
    print(f"Gradients: dW_out1={dW_out1:.4f}, dW_out2={dW_out2:.4f}, db_out={db_out:.4f}")

    print("\nТаблица обновления весов:")
    print("Вес\tБыло\tГрадиент\tСтало")
    weights = [("W11", W11, dW11), ("W12", W12, dW12), ("W21", W21, dW21), ("W22", W22, dW22),
               ("W31", W31, dW31), ("W32", W32, dW32), ("b1", b1, db1), ("b2", b2, db2),
               ("W_out1", W_out1, dW_out1), ("W_out2", W_out2, dW_out2), ("b_out", b_out, db_out)]
    for name, old, grad in weights:
        new = old - eta * grad
        print(f"{name}\t{old:.4f}\t{grad:.4f}\t\t{new:.4f}")


def functionality_mode(model):
    print("\nРЕЖИМ ФУНКЦИОНИРОВАНИЯ")
    print("Введите 7 строк по 5 символов (используйте '#' и '.'):")
    img = []
    for i in range(7):
        row_str = input(f"Строка {i + 1}: ").strip()
        while len(row_str) != 5 or any(c not in ['#', '.'] for c in row_str):
            print("Ошибка! Введите ровно 5 символов ('#' или '.').")
            row_str = input(f"Строка {i + 1}: ").strip()
        row = [1 if c == '#' else 0 for c in row_str]
        img.append(row)

    img_arr = np.array(img)
    img_flat = img_arr.flatten().reshape(1, -1)
    probs = model.predict(img_flat)[0]
    pred_class = np.argmax(probs)
    max_prob = np.max(probs)

    match pred_class:
        case 0:
            class_name = "А"
        case 1:
            class_name = "Б"
        case 2:
            class_name = "В"

    print(f"\nВектор вероятностей: [{probs[0]:.4f}, {probs[1]:.4f}, {probs[2]:.4f}]")
    print(f"Класс: {class_name}")
    print(f"Уверенность: {max_prob:.4f}")

    if max_prob < 0.6:
        print("Вердикт: ОТКАЗ (не распознано, уверенность < 0.6)")
    else:
        print("Вердикт: РАСПОЗНАНО")


def main():
    gen = LetterGenerator()
    X_train, y_train, X_test, y_test = gen.get_dataset()

    print("Задание 1 и 2: Датасет сформирован. Обучающая выборка: 21, Тестовая: 9")
    plot_dataset()

    print("\nЗадание 3: Контроль качества датасета")
    N_fill = np.sum(X_train) + np.sum(X_test)
    print(f"Общее число закрашенных клеток N_fill: {N_fill}")
    dist_within_A = np.mean([hamming_distance(X_train[i], X_train[j]) for i in range(7) for j in range(i + 1, 7)])
    dist_within_B = np.mean(
        [hamming_distance(X_train[i + 7], X_train[j + 7]) for i in range(7) for j in range(i + 1, 7)])
    dist_within_V = np.mean(
        [hamming_distance(X_train[i + 14], X_train[j + 14]) for i in range(7) for j in range(i + 1, 7)])
    print(f"Среднее расстояние Хэмминга внутри класса А: {dist_within_A:.2f}")
    print(f"Среднее расстояние Хэмминга внутри класса Б: {dist_within_B:.2f}")
    print(f"Среднее расстояние Хэмминга внутри класса В: {dist_within_V:.2f}")
    dist_between = np.mean([hamming_distance(X_train[i], X_train[j]) for i in range(21) for j in range(i + 1, 21) if
                            y_train[i] != y_train[j]])
    print(f"Среднее расстояние Хэмминга между классами: {dist_between:.2f}")
    print("Вывод: внутриклассовое расстояние меньше межклассового, классы разделимы.")

    print("\nЗадание 4-6: Базовый эксперимент (H=3)")
    model_base = MLP(35, 3, 3, lr=0.1)
    losses = model_base.train(X_train, y_train, epochs=5000, target_mse=0.05)

    acc_train, _, _ = evaluate_model(model_base, X_train, y_train)
    acc_test, y_pred_test, probs_test = evaluate_model(model_base, X_test, y_test)

    print(f"Эпох: {len(losses)}, Es: {losses[-1]:.4f}")
    print(f"Accuracy Train: {acc_train:.4f}, Accuracy Test: {acc_test:.4f}")

    cm = get_confusion_matrix(y_test, y_pred_test)
    print("Матрица ошибок:")
    print(cm)
    plot_confusion(cm, "Матрица ошибок (H=3)")

    plt.figure(figsize=(8, 4))
    plt.plot(losses)
    plt.title('Сходимость (MSE от эпохи)')
    plt.xlabel('Эпоха')
    plt.ylabel('MSE')
    plt.show()

    print("\nЗадание 7: Исследование скрытого слоя")
    H_values = [2, 3, 6]
    H_results = {h: {'epochs': [], 'acc': []} for h in H_values}
    for h in H_values:
        for seed in range(5):
            np.random.seed(seed)
            m = MLP(35, h, 3, lr=0.1)
            ep = m.train(X_train, y_train, epochs=5000, target_mse=0.05)
            acc, _, _ = evaluate_model(m, X_test, y_test)
            H_results[h]['epochs'].append(len(ep))
            H_results[h]['acc'].append(acc)

    print("H\tЭпохи (mean±std)\tAccuracy (mean±std)")
    for h in H_values:
        print(
            f"{h}\t{np.mean(H_results[h]['epochs']):.1f} ± {np.std(H_results[h]['epochs']):.1f}\t\t{np.mean(H_results[h]['acc']):.4f} ± {np.std(H_results[h]['acc']):.4f}")

    print("\nЗадание 8: Устойчивость к шуму")
    noise_levels = [0, 1, 2, 3, 4, 5, 6]
    noise_acc_mean = []
    noise_acc_std = []

    for m_val in noise_levels:
        accs = []
        for seed in range(5):
            np.random.seed(seed)
            X_test_noisy = np.array([gen.add_noise(x.reshape(7, 5), m_val).flatten() for x in X_test])
            acc, _, _ = evaluate_model(model_base, X_test_noisy, y_test)
            accs.append(acc)
        noise_acc_mean.append(np.mean(accs))
        noise_acc_std.append(np.std(accs))

    plt.figure(figsize=(8, 5))
    plt.errorbar(noise_levels, noise_acc_mean, yerr=noise_acc_std, marker='o', capsize=5)
    plt.title('Зависимость Accuracy от уровня шума')
    plt.xlabel('Уровень шума m (пикселей)')
    plt.ylabel('Accuracy')
    plt.xticks(noise_levels)
    plt.axhline(y=0.8, color='r', linestyle='--', label='Порог 80%')
    plt.legend()
    plt.show()

    min_m = next((m for m, a in zip(noise_levels, noise_acc_mean) if a < 0.8), None)
    print(f"Минимальный уровень шума, при котором accuracy падает ниже 80%: {min_m}")

    print("\nЗадание 9: Карты весов скрытого слоя")
    plot_weights(model_base)

    print("\nЗадание 10: Самые неуверенные примеры")
    plot_unsure_examples(X_test, y_test, probs_test)

    print("\nЗадание 11: Кросс-тест на чужих данных (симуляция)")
    X_friend = np.array(
        [gen.add_noise(gen.A, 2).flatten(), gen.add_noise(gen.B, 1).flatten(), gen.add_noise(gen.V, 3).flatten()])
    y_friend = np.array([0, 1, 2])
    acc_friend, _, _ = evaluate_model(model_base, X_friend, y_friend)
    print(f"Accuracy на чужих данных: {acc_friend:.4f}")

    print("\nЗадание 12: Чужая буква и порог отказа")
    np.random.seed(99)
    alien_img = np.random.randint(0, 2, (7, 5))
    alien_probs = model_base.predict(alien_img.flatten().reshape(1, -1))[0]
    plot_alien(alien_img, alien_probs)

    manual_calculation()
    functionality_mode(model_base)


if __name__ == "__main__":
    main()