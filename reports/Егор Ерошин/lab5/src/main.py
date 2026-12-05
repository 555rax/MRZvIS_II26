import os
import numpy as np
import matplotlib.pyplot as plt

CLASSES = ['Е', 'Р', 'О']
H_BASE = 6
H_LIST = [2, 6, 12]
LR = 0.20
M_MAX = 6
E_STOP = 0.05
MAX_EPOCHS = 5000
TAU = 0.6

PLOTS_DIR = "plots"


def load_dataset(filepath):
    """Читает файл формата 'c1 1' (или '@ 1 1 Е') + 7 строк по 5 символов (# / .)."""
    X, y_idx, meta = [], [], []
    with open(filepath, 'r', encoding='utf-8-sig') as f:
        lines = [line.strip() for line in f if line.strip() and not line.startswith('//')]

    i = 0
    while i < len(lines):
        header = lines[i]
        if header.startswith('@'):
            parts = header[1:].split()
            cls_id = int(parts[0]) - 1
            inst_num = int(parts[1])
        else:
            parts = header.split()
            cls_id = int(parts[0][1:]) - 1
            inst_num = int(parts[1])

        grid = lines[i + 1 : i + 8]
        vec = [1.0 if ch == '#' else 0.0 for row in grid for ch in row]
        X.append(vec)
        y_idx.append(cls_id)
        meta.append((cls_id, inst_num))
        i += 8
    return np.array(X), np.array(y_idx), meta

def to_one_hot(y_idx, num_classes=3):
    Y = np.zeros((len(y_idx), num_classes))
    for i, c in enumerate(y_idx):
        Y[i, c] = 1.0
    return Y

def hamming_distance(v1, v2):
    return np.sum(v1 != v2)

def check_dataset_quality(X, y_idx):
    """Вычисляет N_fill, внутриклассовое и межклассовое расстояния Хэмминга."""
    n_fill = int(np.sum(X))
    intra_dists, inter_dists = [], []
    n = len(X)
    for i in range(n):
        for j in range(i + 1, n):
            d = hamming_distance(X[i], X[j])
            if y_idx[i] == y_idx[j]:
                intra_dists.append(d)
            else:
                inter_dists.append(d)
    mean_intra = np.mean(intra_dists)
    mean_inter = np.mean(inter_dists)
    print("=== КОНТРОЛЬ КАЧЕСТВА ДАТАСЕТА ===")
    print(f"N_fill (общее число закрашенных клеток): {n_fill}")
    print(f"Среднее внутриклассовое расстояние Хэмминга: {mean_intra:.2f} (норма >= 3.0)")
    print(f"Среднее межклассовое расстояние Хэмминга:  {mean_inter:.2f}\n")
    return n_fill, mean_intra, mean_inter

def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z))

def softmax(z):
    z_shift = z - np.max(z)
    exp_z = np.exp(z_shift)
    return exp_z / np.sum(exp_z)

def init_weights(input_dim, hidden_dim, output_dim, seed=42):
    rng = np.random.default_rng(seed)
    W1 = rng.uniform(-0.5, 0.5, (hidden_dim, input_dim))
    b1 = np.zeros(hidden_dim)
    W2 = rng.uniform(-0.5, 0.5, (output_dim, hidden_dim))
    b2 = np.zeros(output_dim)
    return {'W1': W1, 'b1': b1, 'W2': W2, 'b2': b2}

def forward(x, params):
    z1 = params['W1'] @ x + params['b1']
    h = sigmoid(z1)
    z2 = params['W2'] @ h + params['b2']
    p = softmax(z2)
    cache = {'x': x, 'z1': z1, 'h': h, 'z2': z2, 'p': p}
    return p, cache

def compute_loss_ce(p, y_true):
    eps = 1e-12
    return -np.sum(y_true * np.log(p + eps))

def backward(y_true, params, cache):
    """Аналитический градиент для кросс-энтропии + softmax + sigmoid."""
    x, h, p = cache['x'], cache['h'], cache['p']
    dz2 = p - y_true                      # (3,)
    dW2 = np.outer(dz2, h)                # (3, H)
    db2 = dz2                             # (3,)
    dh = params['W2'].T @ dz2             # (H,)
    dz1 = dh * h * (1.0 - h)              # (H,)
    dW1 = np.outer(dz1, x)                # (H, 35)
    db1 = dz1                             # (H,)
    return {'W1': dW1, 'b1': db1, 'W2': dW2, 'b2': db2}

def check_gradients(x, y_true, H=6, eps=1e-6):
    """Численная проверка аналитических градиентов."""
    params = init_weights(35, H, 3, seed=123)
    _, cache = forward(x, params)
    grads = backward(y_true, params, cache)

    max_diff = 0.0
    for key in params:
        param_mat = params[key]
        grad_mat = grads[key]
        it = np.nditer(param_mat, flags=['multi_index'], op_flags=['readwrite'])
        while not it.finished:
            idx = it.multi_index
            orig = param_mat[idx]

            param_mat[idx] = orig + eps
            p_plus, _ = forward(x, params)
            loss_plus = compute_loss_ce(p_plus, y_true)

            param_mat[idx] = orig - eps
            p_minus, _ = forward(x, params)
            loss_minus = compute_loss_ce(p_minus, y_true)

            param_mat[idx] = orig
            num_grad = (loss_plus - loss_minus) / (2 * eps)
            diff = abs(num_grad - grad_mat[idx])
            if diff > max_diff:
                max_diff = diff
            it.iternext()
    print("=== АУДИТ ГРАДИЕНТОВ (ЧИСЛЕННАЯ ПРОВЕРКА) ===")
    print(f"Максимальное расхождение аналитического и численного градиентов: {max_diff:.2e}\n")

def train_mlp(X_train, Y_train, H, lr=0.20, e_stop=0.05, max_epochs=5000, seed=42):
    params = init_weights(35, H, 3, seed=seed)
    rng = np.random.default_rng(seed)
    n_samples = len(X_train)
    loss_history = []

    for epoch in range(1, max_epochs + 1):
        indices = rng.permutation(n_samples)
        for idx in indices:
            x, y = X_train[idx], Y_train[idx]
            _, cache = forward(x, params)
            grads = backward(y, params, cache)
            for k in params:
                params[k] -= lr * grads[k]

        total_loss = 0.0
        for i in range(n_samples):
            p, _ = forward(X_train[i], params)
            total_loss += compute_loss_ce(p, Y_train[i])
        es = total_loss / n_samples
        loss_history.append(es)

        if es <= e_stop:
            break

    return params, epoch, loss_history

def evaluate(X, y_idx, params):
    preds, probs = [], []
    for x in X:
        p, _ = forward(x, params)
        probs.append(p)
        preds.append(np.argmax(p))
    preds = np.array(preds)
    probs = np.array(probs)

    acc = np.mean(preds == y_idx) * 100.0
    cm = np.zeros((3, 3), dtype=int)
    for t, pr in zip(y_idx, preds):
        cm[t, pr] += 1

    max_probs = np.max(probs, axis=1)
    correct_mask = (preds == y_idx)
    conf_correct = np.mean(max_probs[correct_mask]) if np.any(correct_mask) else 0.0
    conf_wrong = np.mean(max_probs[~correct_mask]) if np.any(~correct_mask) else 0.0
    return acc, cm, probs, conf_correct, conf_wrong

def noise_robustness_test(X_test, y_test, params, m_max=6, n_trials=50, seed=42):
    rng = np.random.default_rng(seed)
    acc_total = []
    acc_per_class = {0: [], 1: [], 2: []}

    for m in range(m_max + 1):
        correct_all = 0
        total_all = 0
        correct_cls = {0: 0, 1: 0, 2: 0}
        total_cls = {0: 0, 1: 0, 2: 0}

        for x, y_true in zip(X_test, y_test):
            for _ in range(n_trials):
                x_noisy = x.copy()
                if m > 0:
                    flip_idx = rng.choice(35, size=m, replace=False)
                    x_noisy[flip_idx] = 1.0 - x_noisy[flip_idx]
                p, _ = forward(x_noisy, params)
                pred = np.argmax(p)

                is_ok = int(pred == y_true)
                correct_all += is_ok
                total_all += 1
                correct_cls[y_true] += is_ok
                total_cls[y_true] += 1

        acc_total.append(correct_all / total_all * 100.0)
        for c in range(3):
            acc_per_class[c].append(correct_cls[c] / total_cls[c] * 100.0)

    return acc_total, acc_per_class

def format_grid(x):
    chars = ['#' if v > 0.5 else '.' for v in x]
    return "\n".join("".join(chars[r * 5:(r + 1) * 5]) for r in range(7))

if __name__ == "__main__":
    os.makedirs(PLOTS_DIR, exist_ok=True)

    # Загрузка основного датасета
    X_all, y_all, meta_all = load_dataset("dataset.txt")
    check_dataset_quality(X_all, y_all)

    # Разделение на Train (№1-7) и Test (№8-10)
    train_mask = np.array([m[1] <= 7 for m in meta_all])
    test_mask = ~train_mask

    X_train, y_train = X_all[train_mask], y_all[train_mask]
    X_test, y_test = X_all[test_mask], y_all[test_mask]
    meta_test = [m for m in meta_all if m[1] > 7]
    Y_train = to_one_hot(y_train)

    # Численная проверка градиента
    check_gradients(X_train[0], Y_train[0], H=H_BASE)

    # --- БАЗОВЫЙ ЭКСПЕРИМЕНТ (H = 6) ---
    base_params, base_epochs, base_loss_hist = train_mlp(
        X_train, Y_train, H=H_BASE, lr=LR, e_stop=E_STOP, max_epochs=MAX_EPOCHS, seed=42
    )
    train_acc, train_cm, _, _, _ = evaluate(X_train, y_train, base_params)
    test_acc, test_cm, test_probs, conf_ok, conf_err = evaluate(X_test, y_test, base_params)

    print(f"=== БАЗОВЫЙ ЭКСПЕРИМЕНТ (H = {H_BASE}, lr = {LR}) ===")
    print(f"Число эпох: {base_epochs} | Итоговая Es: {base_loss_hist[-1]:.5f}")
    print(f"Train Accuracy: {train_acc:.2f}% | Test Accuracy: {test_acc:.2f}%")
    print(f"Средняя уверенность (верно): {conf_ok:.4f} | (ошибка): {conf_err:.4f}")
    print("Матрица ошибок (Train):\n", train_cm)
    print("Матрица ошибок (Test):\n", test_cm, "\n")

    # --- ИССЛЕДОВАНИЕ СКРЫТОГО СЛОЯ H in {2, 6, 12} ---
    print("=== ИССЛЕДОВАНИЕ СКРЫТОГО СЛОЯ (5 ЗАПУСКОВ) ===")
    seeds = [10, 20, 30, 42, 99]
    h_results = {}
    for h_val in H_LIST:
        epochs_list, test_accs, not_converged, histories = [], [], 0, []
        n_params = (35 * h_val + h_val) + (h_val * 3 + 3)
        for s in seeds:
            p_h, ep, hist = train_mlp(X_train, Y_train, H=h_val, lr=LR, e_stop=E_STOP, max_epochs=MAX_EPOCHS, seed=s)
            t_acc, _, _, _, _ = evaluate(X_test, y_test, p_h)
            epochs_list.append(ep)
            test_accs.append(t_acc)
            histories.append(hist)
            if hist[-1] > E_STOP:
                not_converged += 1
        h_results[h_val] = {'epochs': epochs_list, 'accs': test_accs, 'histories': histories}
        print(f"H={h_val:2d} | Параметров: {n_params:3d} | Эпохи: {np.mean(epochs_list):.1f} ({min(epochs_list)}-{max(epochs_list)}) | "
              f"Test Acc: {np.mean(test_accs):.1f}% ({min(test_accs):.1f}-{max(test_accs):.1f}%) | Не сошлось: {not_converged}/5")
    print()


    acc_total, acc_cls = noise_robustness_test(X_test, y_test, base_params, m_max=M_MAX)
    print(f"=== ШУМОВОЙ ТЕСТ (m = 0..{M_MAX}) ===")
    for m in range(M_MAX + 1):
        print(f"m={m}: Общая={acc_total[m]:.1f}% | {CLASSES[0]}={acc_cls[0][m]:.1f}%, {CLASSES[1]}={acc_cls[1][m]:.1f}%, {CLASSES[2]}={acc_cls[2][m]:.1f}%")
    print()


    max_p_test = np.max(test_probs, axis=1)
    uncertain_idx = np.argsort(max_p_test)[:3]
    print("=== ТРИ САМЫХ НЕУВЕРЕННЫХ ТЕСТОВЫХ ПРИМЕРА ===")
    for idx in uncertain_idx:
        cls_id, inst_id = meta_test[idx]
        p = test_probs[idx]
        print(f"Буква {CLASSES[cls_id]} (экз. №{inst_id}) -> Вероятности: "
              f"{CLASSES[0]}={p[0]:.4f}, {CLASSES[1]}={p[1]:.4f}, {CLASSES[2]}={p[2]:.4f}")
        print(format_grid(X_test[idx]), "\n")


    plt.figure(figsize=(8, 5))
    for h_val in H_LIST:
        plt.plot(h_results[h_val]['histories'][3], label=f"H = {h_val}")
    plt.axhline(E_STOP, color='r', linestyle='--', label=f"Порог Ee = {E_STOP}")
    plt.yscale('log')
    plt.xlabel("Эпоха")
    plt.ylabel("Кросс-энтропия Es (log)")
    plt.title("Сходимость обучения для разных H")
    plt.legend()
    plt.grid(True, which="both", ls=":")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "1_convergence.png"), dpi=150)
    plt.close()

    # График 2: Диаграмма разброса эпох (5 запусков)
    plt.figure(figsize=(7, 5))
    for h_val in H_LIST:
        eps = h_results[h_val]['epochs']
        plt.scatter([str(h_val)] * len(eps), eps, s=60, zorder=3)
        plt.plot([str(h_val), str(h_val)], [min(eps), max(eps)], color='gray', zorder=2)
    plt.xlabel("Число скрытых нейронов H")
    plt.ylabel("Число эпох до остановки")
    plt.title("Разброс числа эпох по 5 запускам")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "2_epochs_scatter.png"), dpi=150)
    plt.close()

    # График 3: Матрица ошибок на тесте
    plt.figure(figsize=(5.5, 5))
    plt.imshow(test_cm, cmap="Blues")
    plt.xticks(range(3), CLASSES)
    plt.yticks(range(3), CLASSES)
    plt.xlabel("Предсказанный класс")
    plt.ylabel("Истинный класс")
    for r in range(3):
        for c in range(3):
            plt.text(c, r, str(test_cm[r, c]), ha="center", va="center",
                     color="white" if test_cm[r, c] > test_cm.max() / 2 else "black", fontsize=14)
    plt.title("Матрица ошибок (Test)")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "3_confusion_matrix.png"), dpi=150)
    plt.close()

    # График 4: Устойчивость к шуму
    plt.figure(figsize=(8, 5))
    m_vals = list(range(M_MAX + 1))
    plt.plot(m_vals, acc_total, 'k-o', linewidth=2, label="Общая accuracy")
    for c in range(3):
        plt.plot(m_vals, acc_cls[c], '--s', label=f"Класс '{CLASSES[c]}'")
    plt.axhline(80.0, color='r', linestyle=':', label="Порог 80%")
    plt.xlabel("Число инвертированных клеток m")
    plt.ylabel("Accuracy (%)")
    plt.title("Устойчивость к зашумлению входа")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "4_noise_robustness.png"), dpi=150)
    plt.close()

    # График 5: Карты весов скрытых нейронов (H=6)
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.8))
    w1_max = np.max(np.abs(base_params['W1']))
    for j in range(H_BASE):
        ax = axes[j // 3, j % 3]
        im = ax.imshow(base_params['W1'][j].reshape(7, 5), cmap="bwr", vmin=-w1_max, vmax=w1_max)
        w2_str = ", ".join(f"{CLASSES[c]}:{base_params['W2'][c, j]:+.2f}" for c in range(3))
        ax.set_title(f"Нейрон {j + 1}\nW2=[{w2_str}]", fontsize=9.5, pad=8)
        ax.set_xticks(range(5))
        ax.set_yticks(range(7))
    fig.suptitle("Карты весов скрытого слоя (W1)", fontsize=13, y=0.97)
    fig.tight_layout(rect=[0, 0, 0.88, 0.92])
    cbar_ax = fig.add_axes([0.90, 0.15, 0.02, 0.72])
    fig.colorbar(im, cax=cbar_ax)
    plt.savefig(os.path.join(PLOTS_DIR, "5_weight_maps.png"), dpi=150)
    plt.close()

    fig, axes = plt.subplots(1, 3, figsize=(10, 4.2))
    for k, idx in enumerate(uncertain_idx):
        ax = axes[k]
        ax.imshow(X_test[idx].reshape(7, 5), cmap="Greys", vmin=0, vmax=1)
        cls_id, inst_id = meta_test[idx]
        p = test_probs[idx]
        ax.set_title(f"Ист: {CLASSES[cls_id]} (№{inst_id})\np=[{p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f}]", fontsize=10, pad=8)
        ax.set_xticks(range(5))
        ax.set_yticks(range(7))
    fig.suptitle("3 самых неуверенных тестовых примера", fontsize=13, y=0.97)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    plt.savefig(os.path.join(PLOTS_DIR, "6_uncertain_examples.png"), dpi=150)
    plt.close()

    print(f"Все 6 графиков успешно сохранены в папку '{PLOTS_DIR}/'.")
    print("\n=== РЕЖИМ ФУНКЦИОНИРОВАНИЯ (введите 7 строк по 5 символов #/. или 'exit') ===")
    while True:
        first = input("\nСтрока 1 (или 'exit' для выхода): ").strip()
        if first.lower() == 'exit':
            break
        rows = [first]
        for r in range(2, 8):
            rows.append(input(f"Строка {r}: ").strip())
        if len(rows) != 7 or any(len(r) != 5 or set(r) - {'#', '.'} for r in rows):
            print("Ошибка формата! Нужно ровно 7 строк по 5 символов '#' или '.'.")
            continue
        x_in = np.array([1.0 if ch == '#' else 0.0 for row in rows for ch in row])
        p_out, _ = forward(x_in, base_params)
        best_c = int(np.argmax(p_out))
        conf = p_out[best_c]
        decision = CLASSES[best_c] if conf >= TAU else "не распознано"

        print("\nВведённая сетка:")
        print("\n".join(rows))
        print(f"Вероятности: p1({CLASSES[0]})={p_out[0]:.4f}, p2({CLASSES[1]})={p_out[1]:.4f}, p3({CLASSES[2]})={p_out[2]:.4f}")
        print(f"Наиболее вероятный класс: {CLASSES[best_c]} | Уверенность: {conf:.4f}")
        print(f"Итоговое решение (порог tau={TAU}): {decision}")