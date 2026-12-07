import matplotlib.pyplot as plt
import numpy as np

# Параметры варианта № 9
VARIANT = 9
H_BASE = 4
ETA = 0.20
M_MAX = 10
EE_TARGET = 0.05
MAX_EPOCHS = 5000
TAU = 0.6

# Первые три различные буквы фамилии (без Ъ, Ь, Ы)
CLASS_NAMES = ["Ш", "А", "Р"]


def make_one_hot(class_idx: int, num_classes: int = 3) -> np.ndarray:
    """Формирует one-hot вектор вручную без внешних библиотек."""
    vec = np.zeros(num_classes, dtype=np.float64)
    vec[class_idx] = 1.0
    return vec


def softmax(logits: np.ndarray) -> np.ndarray:
    """Численно устойчивый softmax для 1D или 2D массива."""
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=-1, keepdims=True)


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Сигмоида с защитой от переполнения."""
    z_clipped = np.clip(z, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-z_clipped))


def parse_dataset_text(text: str):
    """
    Парсит строки вида:
    # class_idx sample_idx (или: 0 1)
    7 строк по 5 символов ('#' и '.')
    Возвращает X (N, 35), y_idx (N,), sample_ids (N,).
    """
    lines = [
        line.strip() for line in text.strip().splitlines() if line.strip()
    ]
    X_list, y_list, s_list = [], [], []
    i = 0
    while i < len(lines):
        header = lines[i].lstrip("#").strip().split()
        if len(header) >= 2 and header[0].isdigit():
            c_idx = int(header[0])
            s_idx = int(header[1])
            grid_lines = lines[i + 1 : i + 8]
            if len(grid_lines) != 7 or any(len(r) != 5 for r in grid_lines):
                raise ValueError(f"Некорректная сетка после заголовка: {header}")
            vec = []
            for r in grid_lines:
                for ch in r:
                    if ch == "#":
                        vec.append(1.0)
                    elif ch == ".":
                        vec.append(0.0)
                    else:
                        raise ValueError(f"Недопустимый символ '{ch}'")
            X_list.append(np.array(vec, dtype=np.float64))
            y_list.append(c_idx)
            s_list.append(s_idx)
            i += 8
        else:
            i += 1
    return (
        np.array(X_list, dtype=np.float64),
        np.array(y_list, dtype=np.int64),
        np.array(s_list, dtype=np.int64),
    )


def load_dataset_file(filepath: str):
    """Читает датасет из текстового файла."""
    with open(filepath, "r", encoding="utf-8") as f:
        return parse_dataset_text(f.read())


def check_dataset_quality(X: np.ndarray, y: np.ndarray) -> dict:
    """Вычисляет N_fill и средние попарные расстояния Хэмминга внутри и между классами."""
    n_fill = int(np.sum(X))
    intra_dists = []
    inter_dists = []

    n = len(X)
    for i in range(n):
        for j in range(i + 1, n):
            dist = float(np.sum(np.abs(X[i] - X[j])))
            if y[i] == y[j]:
                intra_dists.append(dist)
            else:
                inter_dists.append(dist)

    mean_intra = float(np.mean(intra_dists)) if intra_dists else 0.0
    mean_inter = float(np.mean(inter_dists)) if inter_dists else 0.0

    per_class_intra = {}
    for c in range(3):
        idx = np.where(y == c)[0]
        dists_c = [
            float(np.sum(np.abs(X[idx[a]] - X[idx[b]])))
            for a in range(len(idx))
            for b in range(a + 1, len(idx))
        ]
        per_class_intra[CLASS_NAMES[c]] = (
            float(np.mean(dists_c)) if dists_c else 0.0
        )

    return {
        "N_fill": n_fill,
        "mean_intra_hamming": mean_intra,
        "mean_inter_hamming": mean_inter,
        "per_class_intra": per_class_intra,
    }


class MLP35H3:
    """Многослойный персептрон 35-H-3: скрытый слой sigmoid, выход softmax + cross-entropy."""

    def __init__(self, hidden_dim: int, seed: int = 0):
        self.input_dim = 35
        self.hidden_dim = hidden_dim
        self.output_dim = 3
        rng = np.random.default_rng(seed)

        # W1: (H, 35), b1: (H,)
        limit1 = np.sqrt(6.0 / (self.input_dim + hidden_dim))
        self.W1 = rng.uniform(-limit1, limit1, size=(hidden_dim, self.input_dim))
        self.b1 = np.zeros(hidden_dim, dtype=np.float64)

        # W2: (3, H), b2: (3,)
        limit2 = np.sqrt(6.0 / (hidden_dim + self.output_dim))
        self.W2 = rng.uniform(-limit2, limit2, size=(self.output_dim, hidden_dim))
        self.b2 = np.zeros(self.output_dim, dtype=np.float64)

    def param_count(self) -> int:
        return self.W1.size + self.b1.size + self.W2.size + self.b2.size

    def forward(self, x: np.ndarray) -> dict:
        """Прямой проход для одного вектора x формы (35,)."""
        z1 = self.W1 @ x + self.b1  # (H,)
        a1 = sigmoid(z1)  # (H,)
        z2 = self.W2 @ a1 + self.b2  # (3,)
        probs = softmax(z2)  # (3,)
        return {"x": x, "z1": z1, "a1": a1, "z2": z2, "probs": probs}

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Возвращает вероятности формы (N, 3)."""
        return np.array([self.forward(x)["probs"] for x in X], dtype=np.float64)

    def cross_entropy_loss(self, probs: np.ndarray, y_idx: int) -> float:
        eps = 1e-15
        p_c = np.clip(probs[y_idx], eps, 1.0)
        return float(-np.log(p_c))

    def dataset_ce(self, X: np.ndarray, y: np.ndarray) -> float:
        probs = self.predict_proba(X)
        eps = 1e-15
        p_true = np.clip(probs[np.arange(len(y)), y], eps, 1.0)
        return float(-np.mean(np.log(p_true)))

    def dataset_es(self, X: np.ndarray, y: np.ndarray) -> float:
        """Средняя ошибка по выборке Es (средняя кросс-энтропия)."""
        return self.dataset_ce(X, y)

    def backward(self, cache: dict, y_idx: int) -> dict:
        """
        Аналитические градиенты функции потерь CE = -log(p_{y_idx}) по параметрам.
        Для softmax + cross-entropy: dL/dz2 = probs - y_onehot.
        """
        y_oh = make_one_hot(y_idx, self.output_dim)
        dz2 = cache["probs"] - y_oh  # (3,)

        dW2 = np.outer(dz2, cache["a1"])  # (3, H)
        db2 = dz2.copy()  # (3,)

        da1 = self.W2.T @ dz2  # (H,)
        dz1 = da1 * cache["a1"] * (1.0 - cache["a1"])  # (H,)

        dW1 = np.outer(dz1, cache["x"])  # (H, 35)
        db1 = dz1.copy()  # (H,)

        return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}

    def numerical_gradient(
        self, x: np.ndarray, y_idx: int, eps: float = 1e-6
    ) -> dict:
        """Численная проверка градиентов методом центральных разностей."""
        grads = {}
        for name, param in [
            ("W1", self.W1),
            ("b1", self.b1),
            ("W2", self.W2),
            ("b2", self.b2),
        ]:
            num_grad = np.zeros_like(param)
            it = np.nditer(param, flags=["multi_index"], op_flags=["readwrite"])
            while not it.finished:
                idx = it.multi_index
                orig = param[idx]

                param[idx] = orig + eps
                loss_plus = self.cross_entropy_loss(self.forward(x)["probs"], y_idx)

                param[idx] = orig - eps
                loss_minus = self.cross_entropy_loss(
                    self.forward(x)["probs"], y_idx
                )

                num_grad[idx] = (loss_plus - loss_minus) / (2.0 * eps)
                param[idx] = orig
                it.iternext()
            grads[name] = num_grad
        return grads

    def train_online(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        lr: float = ETA,
        ee_target: float = EE_TARGET,
        max_epochs: int = MAX_EPOCHS,
        seed: int = 0,
    ) -> dict:
        """Обучение в онлайн-режиме с перемешиванием примеров на каждой эпохе."""
        rng = np.random.default_rng(seed)
        es_history = []
        ce_history = []
        reached = False

        init_es = self.dataset_es(X_train, y_train)
        init_ce = self.dataset_ce(X_train, y_train)
        es_history.append(init_es)
        ce_history.append(init_ce)

        if init_es <= ee_target:
            return {
                "epochs": 0,
                "final_es": init_es,
                "final_ce": init_ce,
                "es_history": es_history,
                "ce_history": ce_history,
                "reached_target": True,
            }

        for epoch in range(1, max_epochs + 1):
            perm = rng.permutation(len(X_train))
            for idx in perm:
                x_i = X_train[idx]
                y_i = int(y_train[idx])
                cache = self.forward(x_i)
                grads = self.backward(cache, y_i)

                self.W1 -= lr * grads["W1"]
                self.b1 -= lr * grads["b1"]
                self.W2 -= lr * grads["W2"]
                self.b2 -= lr * grads["b2"]

            es_val = self.dataset_es(X_train, y_train)
            ce_val = self.dataset_ce(X_train, y_train)
            es_history.append(es_val)
            ce_history.append(ce_val)

            if es_val <= ee_target:
                reached = True
                return {
                    "epochs": epoch,
                    "final_es": es_val,
                    "final_ce": ce_val,
                    "es_history": es_history,
                    "ce_history": ce_history,
                    "reached_target": reached,
                }

        return {
            "epochs": max_epochs,
            "final_es": es_history[-1],
            "final_ce": ce_history[-1],
            "es_history": es_history,
            "ce_history": ce_history,
            "reached_target": reached,
        }


def compute_metrics_and_cm(
    model: MLP35H3, X: np.ndarray, y: np.ndarray
) -> dict:
    """Вычисляет accuracy, матрицу ошибок 3x3 и уверенность."""
    probs = model.predict_proba(X)
    preds = np.argmax(probs, axis=1)
    confidences = np.max(probs, axis=1)

    cm = np.zeros((3, 3), dtype=int)
    for true_c, pred_c in zip(y, preds):
        cm[true_c, pred_c] += 1

    acc = float(np.mean(preds == y)) if len(y) > 0 else 0.0
    correct_mask = preds == y
    wrong_mask = ~correct_mask

    mean_conf_correct = (
        float(np.mean(confidences[correct_mask]))
        if np.any(correct_mask)
        else None
    )
    mean_conf_wrong = (
        float(np.mean(confidences[wrong_mask])) if np.any(wrong_mask) else None
    )

    return {
        "probs": probs,
        "preds": preds,
        "confidences": confidences,
        "accuracy": acc,
        "cm": cm,
        "mean_conf_correct": mean_conf_correct,
        "mean_conf_wrong": mean_conf_wrong,
    }


def noise_test(
    model: MLP35H3,
    X_test: np.ndarray,
    y_test: np.ndarray,
    m_max: int = M_MAX,
    n_trials: int = 50,
    seed: int = 123,
) -> dict:
    """Инвертирует 0<->1 в m случайно выбранных клетках каждого тестового примера."""
    rng = np.random.default_rng(seed)
    m_values = list(range(0, m_max + 1))
    overall_acc = []
    per_class_acc = {c: [] for c in range(3)}

    for m in m_values:
        trial_correct_all = []
        trial_correct_class = {c: [] for c in range(3)}
        for _ in range(n_trials):
            for x_orig, y_true in zip(X_test, y_test):
                x_noisy = x_orig.copy()
                if m > 0:
                    flip_idx = rng.choice(35, size=m, replace=False)
                    x_noisy[flip_idx] = 1.0 - x_noisy[flip_idx]
                pred = int(np.argmax(model.forward(x_noisy)["probs"]))
                is_ok = 1.0 if pred == int(y_true) else 0.0
                trial_correct_all.append(is_ok)
                trial_correct_class[int(y_true)].append(is_ok)

        overall_acc.append(float(np.mean(trial_correct_all)))
        for c in range(3):
            per_class_acc[c].append(float(np.mean(trial_correct_class[c])))

    first_below_80 = None
    for m, acc in zip(m_values, overall_acc):
        if acc < 0.80:
            first_below_80 = m
            break

    return {
        "m_values": m_values,
        "overall_acc": overall_acc,
        "per_class_acc": per_class_acc,
        "first_m_below_80": first_below_80,
    }


def rejection_analysis(
    model: MLP35H3, X: np.ndarray, y: np.ndarray, tau: float = TAU
) -> dict:
    """Анализ порога отказа tau: сколько отвергнуто и сколько из них были бы верными."""
    probs = model.predict_proba(X)
    preds = np.argmax(probs, axis=1)
    max_p = np.max(probs, axis=1)

    rejected = max_p < tau
    num_rejected = int(np.sum(rejected))
    rejected_would_be_correct = int(np.sum(rejected & (preds == y)))

    return {
        "num_rejected": num_rejected,
        "total": len(X),
        "rejected_would_be_correct": rejected_would_be_correct,
        "preds": preds,
        "max_p": max_p,
        "probs": probs,
    }


def format_grid_7x5(vec: np.ndarray) -> str:
    grid = vec.reshape(7, 5)
    return "\n".join(
        "".join("#" if val >= 0.5 else "." for val in row) for row in grid
    )


def run_inference_case(
    model: MLP35H3, title: str, grid_str: str, tau: float = TAU
):
    """Режим функционирования для одной сетки 7x5."""
    rows = [r.strip() for r in grid_str.strip().splitlines() if r.strip()]
    assert len(rows) == 7 and all(
        len(r) == 5 for r in rows
    ), "Нужно 7 строк по 5 символов"
    x = np.array(
        [1.0 if ch == "#" else 0.0 for r in rows for ch in r],
        dtype=np.float64,
    )
    probs = model.forward(x)["probs"]
    pred_idx = int(np.argmax(probs))
    conf = float(probs[pred_idx])
    decision = CLASS_NAMES[pred_idx] if conf >= tau else "не распознано"

    print(f"--- {title} ---")
    print(format_grid_7x5(x))
    print(
        f"Вероятности: {CLASS_NAMES[0]}={probs[0]:.4f}, "
        f"{CLASS_NAMES[1]}={probs[1]:.4f}, {CLASS_NAMES[2]}={probs[2]:.4f}"
    )
    print(
        f"Предсказанный класс: {CLASS_NAMES[pred_idx]} | Уверенность: {conf:.4f} | Итог (tau={tau}): {decision}\n"
    )


def plot_all_figures(
    h_runs_data: dict,
    base_model: MLP35H3,
    test_metrics: dict,
    noise_res: dict,
    X_test: np.ndarray,
    y_test: np.ndarray,
    n_fill: int,
):
    """Строит графики из п. 13 с обязательным заголовком: Фамилия, вариант, N_fill."""
    prefix = f"Фамилия | Вар. {VARIANT} | N_fill={n_fill}"

    # 1. Сходимость (Es и CE от эпохи) для трёх значений H (логарифмическая шкала по Y)
    fig, ax = plt.subplots(figsize=(8, 5))
    for h_val in sorted(h_runs_data.keys()):
        run0 = h_runs_data[h_val]["runs"][0]
        ax.plot(
            run0["es_history"],
            label=f"H={h_val} Es (seed=0)",
            linestyle="-",
        )
        ax.plot(
            run0["ce_history"],
            label=f"H={h_val} CE (seed=0)",
            linestyle="--",
            alpha=0.8,
        )
    ax.set_yscale("log")
    ax.set_xlabel("Эпоха")
    ax.set_ylabel("Ошибка (log scale)")
    ax.set_title(f"{prefix} — Сходимость Es и CE для H={sorted(h_runs_data.keys())}")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig("fig1_convergence.png", dpi=150)
    plt.close()

    # 2. Диаграмма разброса числа эпох по 5 запускам для трёх значений H
    fig, ax = plt.subplots(figsize=(7, 4.5))
    h_sorted = sorted(h_runs_data.keys())
    epochs_by_h = [
        [r["epochs"] for r in h_runs_data[h]["runs"]] for h in h_sorted
    ]
    ax.boxplot(epochs_by_h, tick_labels=[f"H={h}" for h in h_sorted])
    for i, vals in enumerate(epochs_by_h, start=1):
        ax.scatter([i] * len(vals), vals, zorder=3)
    ax.set_ylabel("Число эпох")
    ax.set_title(f"{prefix} — Разброс числа эпох (5 запусков)")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("fig2_epochs_spread.png", dpi=150)
    plt.close()

    # 3. Матрица ошибок на тестовой выборке
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    cm = test_metrics["cm"]
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(3))
    ax.set_yticks(range(3))
    ax.set_xticklabels(CLASS_NAMES)
    ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("Предсказанный класс")
    ax.set_ylabel("Истинный класс")
    for r in range(3):
        for c in range(3):
            ax.text(
                c,
                r,
                str(cm[r, c]),
                ha="center",
                va="center",
                color="black",
                fontsize=12,
            )
    plt.colorbar(im, ax=ax)
    ax.set_title(f"{prefix} — Матрица ошибок (тест)")
    plt.tight_layout()
    plt.savefig("fig3_confusion_matrix.png", dpi=150)
    plt.close()

    # 4. Accuracy от числа испорченных клеток m (общий и по классам)
    fig, ax = plt.subplots(figsize=(8, 5))
    m_vals = noise_res["m_values"]
    ax.plot(
        m_vals,
        noise_res["overall_acc"],
        marker="o",
        linewidth=2,
        label="Общая accuracy",
    )
    for c in range(3):
        ax.plot(
            m_vals,
            noise_res["per_class_acc"][c],
            marker="s",
            linestyle="--",
            label=f"Класс {CLASS_NAMES[c]}",
        )
    ax.axhline(0.80, color="red", linestyle=":", label="Порог 80%")
    ax.set_xlabel("Число инвертированных клеток m")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title(f"{prefix} — Устойчивость к шуму (m=0..{M_MAX})")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig("fig4_noise_accuracy.png", dpi=150)
    plt.close()

    # 5. Карты весов скрытых нейронов W1 (симметричная шкала относительно 0)
    h_dim = base_model.hidden_dim
    cols = min(h_dim, 2)
    rows = int(np.ceil(h_dim / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.5 * cols, 4.0 * rows))
    axes_arr = np.atleast_1d(axes).ravel()
    vmax = float(np.max(np.abs(base_model.W1)))
    vmax = vmax if vmax > 0 else 1.0

    for j in range(h_dim):
        ax = axes_arr[j]
        w_grid = base_model.W1[j].reshape(7, 5)
        im = ax.imshow(w_grid, cmap="coolwarm", vmin=-vmax, vmax=vmax)
        ax.set_title(f"Нейрон {j + 1} (W1[{j}])")
        ax.set_xticks(range(5))
        ax.set_yticks(range(7))
        plt.colorbar(im, ax=ax, fraction=0.046)
    for k in range(h_dim, len(axes_arr)):
        axes_arr[k].axis("off")
    fig.suptitle(f"{prefix} — Карты весов скрытого слоя")
    plt.tight_layout()
    plt.savefig("fig5_weight_maps.png", dpi=150)
    plt.close()

    # 6. Три самых неуверенных тестовых примера
    conf = test_metrics["confidences"]
    probs = test_metrics["probs"]
    uncertain_idx = np.argsort(conf)[: min(3, len(conf))]

    fig, axes = plt.subplots(1, len(uncertain_idx), figsize=(4 * len(uncertain_idx), 4))
    axes_u = np.atleast_1d(axes)
    for ax, idx in zip(axes_u, uncertain_idx):
        ax.imshow(X_test[idx].reshape(7, 5), cmap="Greys", vmin=0, vmax=1)
        p_str = ", ".join(
            f"{CLASS_NAMES[c]}:{probs[idx, c]:.2f}" for c in range(3)
        )
        ax.set_title(
            f"Тест #{idx} (ист.: {CLASS_NAMES[y_test[idx]]})\n{p_str}",
            fontsize=9,
        )
        ax.set_xticks(range(5))
        ax.set_yticks(range(7))
    fig.suptitle(f"{prefix} — Наименее уверенные тестовые примеры")
    plt.tight_layout()
    plt.savefig("fig6_uncertain_samples.png", dpi=150)
    plt.close()


def main():
    # 1. Загрузка dataset.txt
    X_all, y_all, s_all = load_dataset_file("dataset.txt")

    # Разделение: экземпляры 1..7 -> train (21), 8..10 -> test (9)
    train_mask = s_all <= 7
    test_mask = s_all >= 8
    X_train, y_train = X_all[train_mask], y_all[train_mask]
    X_test, y_test = X_all[test_mask], y_all[test_mask]

    # 2. Контроль качества датасета
    qa = check_dataset_quality(X_all, y_all)
    print("=== КОНТРОЛЬ КАЧЕСТВА ДАТАСЕТА ===")
    print(f"N_fill = {qa['N_fill']}")
    print(
        f"Среднее внутриклассовое расстояние Хэмминга = {qa['mean_intra_hamming']:.2f}"
    )
    print(
        f"Среднее межклассовое расстояние Хэмминга = {qa['mean_inter_hamming']:.2f}"
    )
    print(f"По классам (внутриклассовое): {qa['per_class_intra']}\n")

    # Проверка градиентов на первом обучающем примере
    check_net = MLP35H3(hidden_dim=H_BASE, seed=10)
    ana_g = check_net.backward(check_net.forward(X_train[0]), int(y_train[0]))
    num_g = check_net.numerical_gradient(X_train[0], int(y_train[0]))
    common_keys = [k for k in ana_g.keys() if k in num_g]
    max_diff = max(
        float(np.max(np.abs(ana_g[k] - num_g[k])))
        for k in common_keys
    )
    print(
        f"Максимальное расхождение аналитического и численного градиентов: {max_diff:.2e}\n"
    )

    # 3. Базовый эксперимент (Вариант 9: H=4, eta=0.20)
    base_model = MLP35H3(hidden_dim=H_BASE, seed=42)
    train_info = base_model.train_online(
        X_train, y_train, lr=ETA, ee_target=EE_TARGET, max_epochs=MAX_EPOCHS, seed=42
    )
    train_m = compute_metrics_and_cm(base_model, X_train, y_train)
    test_m = compute_metrics_and_cm(base_model, X_test, y_test)

    print("=== БАЗОВЫЙ ЭКСПЕРИМЕНТ (H=4, eta=0.20) ===")
    print(
        f"Эпох: {train_info['epochs']} | Итоговая Es: {train_info['final_es']:.4f} | Достигнут критерий: {train_info['reached_target']}"
    )
    print(
        f"Train accuracy: {train_m['accuracy']:.4f} | Test accuracy: {test_m['accuracy']:.4f}"
    )
    print(
        f"Средняя уверенность (верные тест): {test_m['mean_conf_correct']} | (неверные тест): {test_m['mean_conf_wrong']}"
    )
    print("Матрица ошибок Train (3x3):\n", train_m["cm"])
    print("Матрица ошибок Test (3x3):\n", test_m["cm"], "\n")

    # Информация по весам скрытых нейронов
    print("=== АНАЛИЗ КАРТ ВЕСОВ СКРЫТОГО СЛОЯ ===")
    for j in range(base_model.hidden_dim):
        w_j = base_model.W1[j]
        top_idx = int(np.argmax(np.abs(w_j)))
        r, c = divmod(top_idx, 5)
        v_signs = base_model.W2[:, j]
        print(
            f"Нейрон {j + 1}: макс |w| в клетке (стр={r + 1}, стлб={c + 1}), w={w_j[top_idx]:+.3f}; "
            f"веса V[:, {j}] к выходу = {np.round(v_signs, 3)}"
        )
    print()

    # 4. Исследование H in {2, H_base, 2*H_base} = {2, 4, 8}, по 5 запусков
    h_candidates = [2, H_BASE, 2 * H_BASE]
    h_runs_data = {}
    print("=== ИССЛЕДОВАНИЕ ЧИСЛА СКРЫТЫХ НЕЙРОНОВ (5 ЗАПУСКОВ) ===")
    for h_val in h_candidates:
        runs = []
        test_accs = []
        not_reached = 0
        for s in range(5):
            net_h = MLP35H3(hidden_dim=h_val, seed=100 + s)
            t_res = net_h.train_online(
                X_train,
                y_train,
                lr=ETA,
                ee_target=EE_TARGET,
                max_epochs=MAX_EPOCHS,
                seed=200 + s,
            )
            m_res = compute_metrics_and_cm(net_h, X_test, y_test)
            runs.append(t_res)
            test_accs.append(m_res["accuracy"])
            if not t_res["reached_target"]:
                not_reached += 1

        ep_arr = [r["epochs"] for r in runs]
        print(
            f"H={h_val}: params={net_h.param_count()}, "
            f"epochs={np.mean(ep_arr):.1f} ({min(ep_arr)}..{max(ep_arr)}), "
            f"test_acc={np.mean(test_accs):.4f} ({min(test_accs):.4f}..{max(test_accs):.4f}), "
            f"не достигли цели={not_reached}/5"
        )
        h_runs_data[h_val] = {"runs": runs}
    print()

    # 5. Шумовой тест (m = 0..10, 50 реализаций)
    noise_res = noise_test(
        base_model, X_test, y_test, m_max=M_MAX, n_trials=50, seed=777
    )
    print("=== ШУМОВОЙ ТЕСТ ===")
    print(
        f"Наименьшее m с accuracy < 80%: {noise_res['first_m_below_80']}"
    )
    for m, acc in zip(noise_res["m_values"], noise_res["overall_acc"]):
        print(f"  m={m:2d}: общая acc={acc:.3f}")
    print()

    # 6. Порог отказа tau = 0.6 на тесте
    rej_test = rejection_analysis(base_model, X_test, y_test, tau=TAU)
    print("=== ПОРОГ ОТКАЗА (tau = 0.6) ===")
    print(
        f"Тест: отвергнуто {rej_test['num_rejected']} из {rej_test['total']}, "
        f"из них были бы классифицированы верно: {rej_test['rejected_would_be_correct']}"
    )

    # Построение графиков
    plot_all_figures(
        h_runs_data=h_runs_data,
        base_model=base_model,
        test_metrics=test_m,
        noise_res=noise_res,
        X_test=X_test,
        y_test=y_test,
        n_fill=qa["N_fill"],
    )

    # 7. Демонстрация режима функционирования (не менее 9 примеров)
    print("=== РЕЖИМ ФУНКЦИОНИРОВАНИЯ ===")
    for idx in [0, 7, 14]:
        run_inference_case(
            base_model,
            f"Train пример #{idx} (класс {CLASS_NAMES[y_train[idx]]})",
            format_grid_7x5(X_train[idx]),
        )
    for idx in [0, 4, 8]:
        run_inference_case(
            base_model,
            f"Test пример #{idx} (класс {CLASS_NAMES[y_test[idx]]})",
            format_grid_7x5(X_test[idx]),
        )
    # 2 намеренно искажённых примера (m=2 и m=5)
    x_n2 = X_test[0].copy()
    x_n2[[0, 17]] = 1.0 - x_n2[[0, 17]]
    run_inference_case(
        base_model, "Искажённый тест #0 (m=2 клетки)", format_grid_7x5(x_n2)
    )

    x_n5 = X_test[1].copy()
    x_n5[[1, 6, 12, 23, 30]] = 1.0 - x_n5[[1, 6, 12, 23, 30]]
    run_inference_case(
        base_model, "Искажённый тест #1 (m=5 клеток)", format_grid_7x5(x_n5)
    )

    # «Чужая» буква (например, «Т» вне набора)
    foreign_letter = """
#####
..#..
..#..
..#..
..#..
..#..
..#..
"""
    run_inference_case(base_model, "«Чужая» буква", foreign_letter)


if __name__ == "__main__":
    main()