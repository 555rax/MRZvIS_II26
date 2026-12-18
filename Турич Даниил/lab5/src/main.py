# -*- coding: utf-8 -*-
# main.py — ЛР №5, вариант 6 (Турич Д.А.)
# Многослойный персептрон 35-H-3 для классификации букв Т, У, Р
# Классы: Т, У, Р; H=3; eta=0.20; m_max=10

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# --- Параметры варианта ---
STUDENT_SURNAME = "Турич"
STUDENT_INITIALS = "Д.А."
VARIANT_NUM = 6

CLASS_LETTERS = ["Т", "У", "Р"]
HIDDEN_UNITS = 3
LEARNING_RATE = 0.20
MAX_NOISE_FLIPS = 10

TARGET_MSE = 0.05
MAX_TRAINING_EPOCHS = 5000
REJECT_THRESHOLD = 0.6

NOISE_TRIALS = 50
RANDOM_SEEDS = [1, 2, 3, 4, 5]
MAIN_SEED = 1

GRID_ROWS = 7
GRID_COLS = 5
INPUT_SIZE = GRID_ROWS * GRID_COLS
N_CLASSES = 3

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PLOT_DIR = os.path.join(BASE_DIR, "plots")


# ============================================================
# 1. Загрузка и подготовка данных
# ============================================================
def parse_dataset(filepath):
    """Читает файл с сетками (UTF-8 или Windows-1251), возвращает (X, y, inst, letter_ids)."""
    with open(filepath, "rb") as fh:
        raw_bytes = fh.read()

    # Пробуем UTF-8 (с BOM и без), иначе — Windows-1251 (ANSI)
    try:
        content = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        content = raw_bytes.decode("cp1251", errors="replace")

    raw = [line.strip() for line in content.splitlines()
           if line.strip() and not line.startswith("///")]

    samples, targets, inst_nums, letter_ids = [], [], [], []
    pos = 0
    while pos < len(raw):
        header = raw[pos]
        block = raw[pos + 1:pos + 1 + GRID_ROWS]

        if not header.startswith("@") or len(block) != GRID_ROWS:
            raise ValueError(f"Неверный формат записи: {header!r}")
        for r in block:
            if len(r) != GRID_COLS or set(r) - set("#."):
                raise ValueError(f"Некорректная строка сетки: {r!r}")

        tokens = header[1:].split()
        samples.append(flatten_grid(block))
        targets.append(int(tokens[0]) - 1)
        inst_nums.append(int(tokens[1]))
        letter_ids.append(tokens[2])
        pos += GRID_ROWS + 1

    return (np.array(samples), np.array(targets),
            np.array(inst_nums), letter_ids)


def flatten_grid(rows):
    return np.array([1.0 if ch == "#" else 0.0
                     for line in rows for ch in line], dtype=float)


def unflatten_grid(vec):
    return ["".join("#" if vec[r * GRID_COLS + c] > 0.5 else "."
                    for c in range(GRID_COLS))
            for r in range(GRID_ROWS)]


def make_one_hot(labels, n=N_CLASSES):
    out = np.zeros((len(labels), n))
    for idx, lab in enumerate(labels):
        out[idx, lab] = 1.0
    return out


def train_test_split(X, y, inst):
    is_train = inst <= 7
    return (X[is_train], y[is_train], inst[is_train],
            X[~is_train], y[~is_train], inst[~is_train])


# ============================================================
# 2. Контроль качества датасета
# ============================================================
def hamming_dist(a, b):
    return int(np.count_nonzero(a != b))


def analyze_dataset(X, y):
    intra_dists, inter_dists = [], []
    by_class = {c: [] for c in range(N_CLASSES)}
    by_pair = {}

    for i in range(len(X)):
        for j in range(i + 1, len(X)):
            d = hamming_dist(X[i], X[j])
            if y[i] == y[j]:
                intra_dists.append(d)
                by_class[y[i]].append(d)
            else:
                inter_dists.append(d)
                pair = tuple(sorted((y[i], y[j])))
                by_pair.setdefault(pair, []).append(d)

    return {
        "filled": int(X.sum()),
        "avg_intra": float(np.mean(intra_dists)),
        "avg_inter": float(np.mean(inter_dists)),
        "per_class_intra": {c: float(np.mean(v)) for c, v in by_class.items()},
        "per_pair_inter": {k: float(np.mean(v)) for k, v in by_pair.items()},
    }


# ============================================================
# 3. Архитектура и обучение сети
# ============================================================
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))


def softmax(z):
    shifted = z - np.max(z)
    exps = np.exp(shifted)
    return exps / exps.sum()


def create_weights(hidden_size, seed):
    rng = np.random.default_rng(seed)
    return {
        "W1": rng.uniform(-0.5, 0.5, (hidden_size, INPUT_SIZE)),
        "b1": rng.uniform(-0.5, 0.5, hidden_size),
        "W2": rng.uniform(-0.5, 0.5, (N_CLASSES, hidden_size)),
        "b2": rng.uniform(-0.5, 0.5, N_CLASSES),
    }


def count_parameters(hidden_size):
    return hidden_size * INPUT_SIZE + hidden_size + N_CLASSES * hidden_size + N_CLASSES


def forward_pass(params, x):
    h = sigmoid(params["W1"] @ x + params["b1"])
    logits = params["W2"] @ h + params["b2"]
    return h, softmax(logits)


def compute_gradients(params, x, y, h, p):
    d_out = p - y
    d_hidden = (params["W2"].T @ d_out) * h * (1.0 - h)
    return {
        "W2": np.outer(d_out, h),
        "b2": d_out,
        "W1": np.outer(d_hidden, x),
        "b1": d_hidden,
    }


def apply_update(params, grads, lr):
    for name in params:
        params[name] -= lr * grads[name]


def compute_ce(y, p):
    return -float(np.sum(y * np.log(p + 1e-12)))


def batch_probabilities(params, X):
    return np.array([forward_pass(params, x)[1] for x in X])


def compute_losses(params, X, Y):
    probs = batch_probabilities(params, X)
    mse_list = [0.5 * np.sum((t - q) ** 2) for t, q in zip(Y, probs)]
    ce_list = [compute_ce(t, q) for t, q in zip(Y, probs)]
    return float(np.mean(mse_list)), float(np.mean(ce_list))


def train_network(X, Y, hidden_size, lr=LEARNING_RATE, seed=MAIN_SEED):
    params = create_weights(hidden_size, seed)
    shuffle_rng = np.random.default_rng(seed + 1000)
    history = {"mse": [], "ce": [], "converged": False, "epochs": 0}

    for epoch in range(1, MAX_TRAINING_EPOCHS + 1):
        for sample_idx in shuffle_rng.permutation(len(X)):
            h, p = forward_pass(params, X[sample_idx])
            grads = compute_gradients(params, X[sample_idx], Y[sample_idx], h, p)
            apply_update(params, grads, lr)

        mse, ce = compute_losses(params, X, Y)
        history["mse"].append(mse)
        history["ce"].append(ce)
        history["epochs"] = epoch

        if mse <= TARGET_MSE:
            history["converged"] = True
            break

    return params, history


# ============================================================
# 4. Метрики и матрица ошибок
# ============================================================
def calc_accuracy(y_true, y_pred):
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def build_confusion(y_true, y_pred):
    M = np.zeros((N_CLASSES, N_CLASSES), dtype=int)
    for t, p in zip(y_true, y_pred):
        M[t, p] += 1
    return M


def format_confusion(M):
    header = " " + " ".join(f"{L:>3}" for L in CLASS_LETTERS) + "  <- ответ\n"
    body = ""
    for i in range(N_CLASSES):
        row = " ".join(f"{v:>3}" for v in M[i])
        body += f" {CLASS_LETTERS[i]}  {row}\n"
    return header + body


# ============================================================
# 5. Проверка градиентов
# ============================================================
def numeric_grad(params, x, y, eps=1e-5):
    result = {}
    for name, arr in params.items():
        grad = np.zeros_like(arr)
        for idx in np.ndindex(arr.shape):
            orig = arr[idx]
            arr[idx] = orig + eps
            loss_plus = compute_ce(y, forward_pass(params, x)[1])
            arr[idx] = orig - eps
            loss_minus = compute_ce(y, forward_pass(params, x)[1])
            arr[idx] = orig
            grad[idx] = (loss_plus - loss_minus) / (2 * eps)
        result[name] = grad
    return result


def check_gradients(params, x, y):
    analytic = compute_gradients(params, x, y, *forward_pass(params, x))
    numeric = numeric_grad(params, x, y)
    errors = {}
    for key in ("W1", "b1", "W2", "b2"):
        num = np.linalg.norm(analytic[key] - numeric[key])
        den = np.linalg.norm(analytic[key]) + np.linalg.norm(numeric[key])
        errors[key] = num / den if den > 1e-12 else 0.0
    return errors


# ============================================================
# 6. Шумовой тест
# ============================================================
def add_flips(x, n_flips, rng):
    y = x.copy()
    if n_flips > 0:
        positions = rng.choice(INPUT_SIZE, size=n_flips, replace=False)
        y[positions] = 1.0 - y[positions]
    return y


def run_noise_test(params, X, y, seed=123):
    rng = np.random.default_rng(seed)
    overall = np.zeros(MAX_NOISE_FLIPS + 1)
    per_class = np.zeros((MAX_NOISE_FLIPS + 1, N_CLASSES))

    for m in range(MAX_NOISE_FLIPS + 1):
        acc_per_sample = np.array([
            np.mean([np.argmax(forward_pass(params, add_flips(x, m, rng))[1]) == y[k]
                     for _ in range(NOISE_TRIALS)])
            for k, x in enumerate(X)
        ])
        overall[m] = acc_per_sample.mean()
        per_class[m] = [acc_per_sample[y == c].mean() for c in range(N_CLASSES)]

    return overall, per_class


# ============================================================
# 7. Порог отказа и режим функционирования
# ============================================================
def make_decision(probs, tau=REJECT_THRESHOLD):
    best = int(np.argmax(probs))
    if probs[best] >= tau:
        return best, float(probs[best])
    return None, float(probs[best])


def rejection_summary(params, X, y=None):
    n_rejected = 0
    n_correct_if_accepted = 0
    for k, x in enumerate(X):
        p = forward_pass(params, x)[1]
        cls, _ = make_decision(p)
        if cls is None:
            n_rejected += 1
            if y is not None and np.argmax(p) == y[k]:
                n_correct_if_accepted += 1
    return n_rejected, n_correct_if_accepted


def show_classification(params, grid_rows, label=""):
    probs = forward_pass(params, flatten_grid(grid_rows))[1]
    cls, confidence = make_decision(probs)

    print(f"--- {label} ---")
    for r in grid_rows:
        print(" " + r)
    prob_str = ", ".join(f"p({CLASS_LETTERS[i]})={probs[i]:.4f}"
                         for i in range(N_CLASSES))
    print(" " + prob_str)

    top = CLASS_LETTERS[int(np.argmax(probs))]
    if cls is None:
        status = f"ОТКАЗ (уверенность {confidence:.4f} < {REJECT_THRESHOLD})"
    else:
        status = f"буква «{CLASS_LETTERS[cls]}»"
    print(f" Ответ: {top}, уверенность {confidence:.4f} -> {status}\n")


def run_interactive(params):
    print("\nИнтерактивный режим: вводите 7 строк по 5 символов (#/.). "
          "Пустая строка — выход.")
    while True:
        rows = []
        while len(rows) < GRID_ROWS:
            line = input(f" строка {len(rows)+1}: ").strip()
            if not line:
                return
            if len(line) == GRID_COLS and not set(line) - set("#."):
                rows.append(line)
            else:
                print(" Ошибка: нужно 5 символов '#' или '.'")
        show_classification(params, rows, "Введённая сетка")


# ============================================================
# 8. Графики
# ============================================================
def plot_title(text, n_fill):
    return (f"{text}\n{STUDENT_SURNAME} {STUDENT_INITIALS}, "
            f"вариант {VARIANT_NUM}, Nfill = {n_fill}")


def save_figure(fig, filename):
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, filename), dpi=150, bbox_inches="tight")
    plt.close(fig)


def draw_sample(ax, x, label):
    ax.imshow(x.reshape(GRID_ROWS, GRID_COLS), cmap="Greys", vmin=0, vmax=1)
    ax.set_xticks(np.arange(-0.5, GRID_COLS, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, GRID_ROWS, 1), minor=True)
    ax.grid(which="minor", color="lightgray", lw=0.6)
    ax.tick_params(which="both", length=0, labelbottom=False, labelleft=False)
    ax.set_title(label, fontsize=8)


def plot_dataset_image(X, y, inst, n_fill):
    fig, axes = plt.subplots(N_CLASSES, 10, figsize=(12, 5.4))
    for c in range(N_CLASSES):
        for n in range(1, 11):
            idx = np.where((y == c) & (inst == n))[0][0]
            tag = f"{CLASS_LETTERS[c]}{n}" + (" (тест)" if n >= 8 else "")
            draw_sample(axes[c, n - 1], X[idx], tag)
    fig.suptitle(plot_title("Датасет: 30 сеток 7×5", n_fill))
    save_figure(fig, "00_dataset.png")


def plot_convergence_curves(histories, n_fill):
    fig, ax = plt.subplots(figsize=(9, 5.5))
    colors = ["tab:blue", "tab:orange", "tab:green"]
    for (H, hist), color in zip(histories.items(), colors):
        epochs = np.arange(1, len(hist["mse"]) + 1)
        ax.plot(epochs, hist["mse"], color=color, lw=2, label=f"Es, H={H}")
        ax.plot(epochs, hist["ce"], color=color, lw=1.5, ls="--", label=f"CE, H={H}")
    ax.axhline(TARGET_MSE, color="red", ls=":", label=f"Ee = {TARGET_MSE}")
    ax.set(yscale="log", xlabel="Эпоха", ylabel="Ошибка (log)",
           title=plot_title("Сходимость: Es и CE по эпохам", n_fill))
    ax.grid(alpha=0.3, which="both")
    ax.legend(ncol=2)
    save_figure(fig, "01_convergence.png")


def plot_epoch_distribution(study, n_fill):
    fig, ax = plt.subplots(figsize=(7, 5))
    for i, (H, runs) in enumerate(study.items()):
        epochs = [r["epochs"] for r in runs]
        xs = i + np.linspace(-0.12, 0.12, len(epochs))
        ax.scatter(xs, epochs, s=60, zorder=3, label=f"H={H}")
        ax.hlines(np.mean(epochs), i - 0.25, i + 0.25, colors="k", lw=2)
    ax.set_xticks(range(len(study)), [f"H = {H}" for H in study])
    ax.set(ylabel="Эпох до Es ≤ 0.05",
           title=plot_title("Разброс числа эпох (5 запусков)", n_fill))
    ax.grid(alpha=0.3)
    ax.legend()
    save_figure(fig, "02_epochs_scatter.png")


def plot_confusion_matrix(M, n_fill, filename, caption):
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    im = ax.imshow(M, cmap="Blues", vmin=0)
    vmax = M.max() if M.max() > 0 else 1
    for i in range(N_CLASSES):
        for j in range(N_CLASSES):
            ax.text(j, i, M[i, j], ha="center", va="center", fontsize=16,
                    color="white" if M[i, j] > vmax / 2 else "black")
    ax.set_xticks(range(N_CLASSES), CLASS_LETTERS)
    ax.set_yticks(range(N_CLASSES), CLASS_LETTERS)
    ax.set(xlabel="Ответ сети", ylabel="Истинный класс")
    ax.set_title(plot_title(caption, n_fill), fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046)
    save_figure(fig, filename)


def plot_noise_curve(overall, per_class, n_fill):
    m_vals = np.arange(MAX_NOISE_FLIPS + 1)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(m_vals, overall * 100, "k-o", lw=2.5, label="Все классы")
    markers = "s^D"
    for c in range(N_CLASSES):
        ax.plot(m_vals, per_class[:, c] * 100, marker=markers[c], lw=1.5,
                label=f"Буква {CLASS_LETTERS[c]}")
    ax.axhline(80, color="red", ls="--", label="80 %")
    ax.set(xlabel="Число инвертированных клеток m",
           ylabel="Accuracy на тесте, %", ylim=(0, 105),
           xticks=m_vals,
           title=plot_title(
               f"Устойчивость к шуму ({NOISE_TRIALS} искажений на пример)",
               n_fill))
    ax.grid(alpha=0.3)
    ax.legend()
    save_figure(fig, "05_noise.png")


def plot_weight_maps(params, n_fill):
    H = params["W1"].shape[0]
    vmax = np.max(np.abs(params["W1"]))
    fig, axes = plt.subplots(1, H, figsize=(3.2 * H + 1, 4.6))
    if H == 1:
        axes = [axes]

    im = None
    for j, ax in enumerate(axes):
        w = params["W1"][j].reshape(GRID_ROWS, GRID_COLS)
        im = ax.imshow(w, cmap="bwr", vmin=-vmax, vmax=vmax)
        for r, c in np.ndindex(w.shape):
            ax.text(c, r, f"{w[r, c]:.1f}", ha="center", va="center",
                    fontsize=7, color="black")
        v = params["W2"][:, j]
        v_str = ", ".join(f"{CLASS_LETTERS[k]}:{v[k]:+.2f}"
                          for k in range(N_CLASSES))
        ax.set_title(f"Нейрон {j+1}\nv = [{v_str}]", fontsize=9)
        ax.set_xticks(range(GRID_COLS), range(1, GRID_COLS + 1))
        ax.set_yticks(range(GRID_ROWS), range(1, GRID_ROWS + 1))

    fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.03)
    fig.suptitle(plot_title("Карты весов скрытых нейронов", n_fill), y=1.08)
    fig.savefig(os.path.join(PLOT_DIR, "06_weights.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_uncertain_samples(items, n_fill):
    n = len(items)
    fig, axes = plt.subplots(1, n, figsize=(3.4 * n, 4.6))
    if n == 1:
        axes = [axes]
    for ax, it in zip(axes, items):
        lines = [f"Истина: {CLASS_LETTERS[it['target']]}, экз. №{it['instance']}"]
        for k in range(N_CLASSES):
            lines.append(f"p({CLASS_LETTERS[k]}) = {it['probs'][k]:.4f}")
        draw_sample(ax, it["sample"], "\n".join(lines))
    fig.suptitle(plot_title("Три самых неуверенных тестовых примера", n_fill))
    save_figure(fig, "07_uncertain.png")


# ============================================================
# 9. Главная функция
# ============================================================
def main():
    os.makedirs(PLOT_DIR, exist_ok=True)

    X, y, inst, _ = parse_dataset(os.path.join(BASE_DIR, "dataset.txt"))
    X_tr, y_tr, inst_tr, X_te, y_te, inst_te = train_test_split(X, y, inst)
    Y_tr = make_one_hot(y_tr)

    quality = analyze_dataset(X, y)
    n_fill = quality["filled"]

    print(f"{STUDENT_SURNAME} {STUDENT_INITIALS}, вариант {VARIANT_NUM}: "
          f"классы {', '.join(CLASS_LETTERS)}; H = {HIDDEN_UNITS}, "
          f"eta = {LEARNING_RATE}, m_max = {MAX_NOISE_FLIPS}")
    print(f"Всего объектов: {len(X)} (обучение {len(X_tr)}, тест {len(X_te)})")

    print("\n=== Контроль качества датасета ===")
    print(f"N_fill = {n_fill}")
    print(f"Хэмминг внутри классов = {quality['avg_intra']:.2f} "
          f"({'OK' if quality['avg_intra'] >= 3 else '< 3'}), "
          f"между классами = {quality['avg_inter']:.2f}")
    print(" внутри: " + ", ".join(
        f"{CLASS_LETTERS[c]} {quality['per_class_intra'][c]:.2f}"
        for c in range(N_CLASSES)))
    print(" между: " + ", ".join(
        f"{CLASS_LETTERS[a]}-{CLASS_LETTERS[b]} {d:.2f}"
        for (a, b), d in quality["per_pair_inter"].items()))
    plot_dataset_image(X, y, inst, n_fill)

    # --- Проверка градиентов ---
    print("\n=== Проверка градиентов (аналитический vs численный) ===")
    init_params = create_weights(HIDDEN_UNITS, MAIN_SEED)
    grad_errors = check_gradients(init_params, X_tr[0], Y_tr[0])
    print(" " + ", ".join(f"{k}: {v:.1e}" for k, v in grad_errors.items()))

    h0, p0 = forward_pass(init_params, X_tr[0])
    g0 = compute_gradients(init_params, X_tr[0], Y_tr[0], h0, p0)
    print(f"Шаг обучения на {CLASS_LETTERS[0]}1: h = {np.round(h0, 4)}, p = {np.round(p0, 4)}")
    print(f" delta2 = {np.round(p0 - Y_tr[0], 4)}, delta1 = {np.round(g0['b1'], 4)}")
    ce_before = compute_ce(Y_tr[0], p0)
    apply_update(init_params, g0, LEARNING_RATE)
    ce_after = compute_ce(Y_tr[0], forward_pass(init_params, X_tr[0])[1])
    print(f" CE до шага = {ce_before:.5f}, после шага = {ce_after:.5f}")

    # --- Базовый эксперимент ---
    print(f"\n=== Базовый эксперимент (H = {HIDDEN_UNITS}, eta = {LEARNING_RATE}) ===")
    params, hist = train_network(X_tr, Y_tr, HIDDEN_UNITS)
    es, ce = compute_losses(params, X_tr, Y_tr)
    probs_te = batch_probabilities(params, X_te)
    pred_tr = batch_probabilities(params, X_tr).argmax(1)
    pred_te = probs_te.argmax(1)
    correct_te = pred_te == y_te
    conf_te = probs_te.max(1)

    status = "достигнут" if hist["converged"] else "НЕ достигнут"
    print(f"Эпох: {hist['epochs']} (критерий {status}), Es = {es:.4f}, CE = {ce:.4f}")
    print(f"Accuracy: обучение = {calc_accuracy(y_tr, pred_tr):.1%}, "
          f"тест = {calc_accuracy(y_te, pred_te):.1%}")
    print("Матрица ошибок (обучение):\n"
          + format_confusion(build_confusion(y_tr, pred_tr)))
    print("Матрица ошибок (тест):\n"
          + format_confusion(build_confusion(y_te, pred_te)))

    conf_correct = conf_te[correct_te].mean() if correct_te.any() else 0.0
    conf_wrong = conf_te[~correct_te].mean() if (~correct_te).any() else None
    msg = f"Уверенность на тесте: верные {conf_correct:.4f}, неверные "
    msg += f"{conf_wrong:.4f}" if conf_wrong is not None else "—"
    print(msg)

    for k in np.where(~correct_te)[0]:
        print(f" ошибка: {CLASS_LETTERS[y_te[k]]}{inst_te[k]} -> "
              f"{CLASS_LETTERS[pred_te[k]]}, p = {np.round(probs_te[k], 4)}")

    plot_confusion_matrix(build_confusion(y_te, pred_te), n_fill,
                          "03_confusion_test.png", "Матрица ошибок, тест")
    plot_confusion_matrix(build_confusion(y_tr, pred_tr), n_fill,
                          "04_confusion_train.png", "Матрица ошибок, обучение")

    # --- Исследование H ---
    print("\n=== Исследование скрытого слоя H (5 запусков) ===")
    study, conv_histories = {}, {}
    for H in [2, HIDDEN_UNITS, 2 * HIDDEN_UNITS]:
        study[H] = []
        for seed in RANDOM_SEEDS:
            P_s, hist_s = train_network(X_tr, Y_tr, H, LEARNING_RATE, seed)
            study[H].append({
                "epochs": hist_s["epochs"],
                "converged": hist_s["converged"],
                "acc": calc_accuracy(
                    y_te, batch_probabilities(P_s, X_te).argmax(1)),
            })
            if seed == MAIN_SEED:
                conv_histories[H] = hist_s

        ep_list = [r["epochs"] for r in study[H]]
        acc_list = [r["acc"] * 100 for r in study[H]]
        no_conv = sum(1 for r in study[H] if not r["converged"])
        print(f" H={H}: эпохи {np.mean(ep_list):.1f} "
              f"({min(ep_list)}-{max(ep_list)}), "
              f"acc {np.mean(acc_list):.1f}% "
              f"({min(acc_list):.1f}-{max(acc_list):.1f}), "
              f"не сошлось {no_conv}, параметров {count_parameters(H)}")

    plot_convergence_curves(conv_histories, n_fill)
    plot_epoch_distribution(study, n_fill)

    # --- Шумовой тест ---
    print(f"\n=== Шумовой тест ({NOISE_TRIALS} искажений на пример) ===")
    overall_noise, per_class_noise = run_noise_test(params, X_te, y_te)
    print("   m | общая  | " + " | ".join(f"   {L}  " for L in CLASS_LETTERS))
    for m in range(MAX_NOISE_FLIPS + 1):
        row = " | ".join(f"{v:6.1%}" for v in per_class_noise[m])
        print(f" {m:2d} | {overall_noise[m]:6.1%} | {row}")
    below_80 = [m for m in range(MAX_NOISE_FLIPS + 1) if overall_noise[m] < 0.8]
    first_below = str(below_80[0]) if below_80 else "—"
    print(f"Accuracy < 80% впервые при m = {first_below}")
    plot_noise_curve(overall_noise, per_class_noise, n_fill)

    # --- Карты весов ---
    print("\n=== Карты весов ===")
    for j in range(HIDDEN_UNITS):
        v = params["W2"][:, j]
        w = params["W1"][j]
        top4 = np.argsort(-np.abs(w))[:4]
        top_str = ", ".join(
            f"({i // GRID_COLS + 1},{i % GRID_COLS + 1}) {w[i]:+.2f}"
            for i in top4)
        print(f" Нейрон {j+1}: «за» {CLASS_LETTERS[np.argmax(v)]}, "
              f"«против» {CLASS_LETTERS[np.argmin(v)]}; "
              f"v = {np.round(v, 2)}; |w|max: {top_str}")
    plot_weight_maps(params, n_fill)

    # --- Неуверенные примеры ---
    print("\n=== Три самых неуверенных тестовых примера ===")
    order = np.argsort(conf_te)[:3]
    for k in order:
        probs_str = ", ".join(
            f"p({CLASS_LETTERS[c]})={probs_te[k, c]:.4f}"
            for c in range(N_CLASSES))
        print(f" {CLASS_LETTERS[y_te[k]]}{inst_te[k]} : "
              f"ответ {CLASS_LETTERS[pred_te[k]]}, {probs_str}")

    uncertain_items = [{
        "sample": X_te[k],
        "target": y_te[k],
        "instance": inst_te[k],
        "probs": probs_te[k],
    } for k in order]
    plot_uncertain_samples(uncertain_items, n_fill)

    # --- Кросс-тест на чужом почерке ---
    print("\n=== Кросс-тест на чужом почерке ===")
    X_foreign, y_foreign, inst_foreign, _ = parse_dataset(
        os.path.join(BASE_DIR, "foreign.txt"))
    probs_foreign = batch_probabilities(params, X_foreign)
    for k in range(len(X_foreign)):
        print(f" {CLASS_LETTERS[y_foreign[k]]}{inst_foreign[k]} -> "
              f"{CLASS_LETTERS[probs_foreign[k].argmax()]}, "
              f"p = {np.round(probs_foreign[k], 4)}")
    print(f"Accuracy: чужой почерк "
          f"{calc_accuracy(y_foreign, probs_foreign.argmax(1)):.1%}, "
          f"свой тест {calc_accuracy(y_te, pred_te):.1%}")

    # --- Чужая буква + порог отказа ---
    print("\n=== «Чужая» буква и порог отказа tau = 0.6 ===")
    X_alien, _, _, alien_names = parse_dataset(
        os.path.join(BASE_DIR, "alien.txt"))
    probs_alien = forward_pass(params, X_alien[0])[1]
    alien_cls, _ = make_decision(probs_alien)
    alien_str = (f"«{alien_names[0]}» -> «{CLASS_LETTERS[probs_alien.argmax()]}», "
                 f"p = {np.round(probs_alien, 4)}, решение: "
                 + ("НЕ РАСПОЗНАНО" if alien_cls is None else "принято"))
    print(alien_str)

    for name, XX, yy in [("тест", X_te, y_te),
                         ("чужой почерк", X_foreign, y_foreign),
                         ("«чужая» буква", X_alien, None)]:
        r, w = rejection_summary(params, XX, yy)
        print(f" {name}: всего {len(XX)}, отвергнуто {r}, "
              f"из них были бы верными {w}")

    # --- Режим функционирования ---
    print("\n=== Режим функционирования ===")
    demo = []
    for c in range(N_CLASSES):
        idx = np.where((y_tr == c) & (inst_tr == 1))[0][0]
        demo.append((f"обучение: {CLASS_LETTERS[c]}1", X_tr[idx]))
    for c in range(N_CLASSES):
        idx = np.where((y_te == c) & (inst_te == 8 + c))[0][0]
        demo.append((f"тест: {CLASS_LETTERS[c]}{8 + c}", X_te[idx]))

    rng = np.random.default_rng(7)
    for c, m in [(0, 3), (2, 5)]:
        idx = np.where((y_te == c) & (inst_te == 8))[0][0]
        noisy = add_flips(X_te[idx], m, rng)
        demo.append((f"искажённая {CLASS_LETTERS[c]}8, изменено клеток: {m}",
                     noisy))

    demo.append((f"«чужая» буква {alien_names[0]}", X_alien[0]))
    for k in (1, 5):
        demo.append((f"чужой почерк: {CLASS_LETTERS[y_foreign[k]]}{inst_foreign[k]}",
                     X_foreign[k]))

    for text, vec in demo:
        show_classification(params, unflatten_grid(vec), text)

    if "--interactive" in sys.argv:
        run_interactive(params)


if __name__ == "__main__":
    main()
