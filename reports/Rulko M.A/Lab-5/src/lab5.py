from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

@dataclass(frozen=True)
class ExperimentConfig:
    surname: str = "Кушнеревич"
    initials: str = "Е.А."
    group: str = "ИИ-26"
    variant_no: int = 8
    letters: tuple[str, ...] = ("К", "У", "Ш")

    dataset_path: Path = Path(r"C:\Users\User\Desktop\News\dataset.txt")
    grid_rows: int = 7
    grid_cols: int = 5
    train_max_inst: int = 7

    hidden_size: int = 6
    eta: float = 0.1
    m_max: int = 8
    ee: float = 0.05
    max_epochs: int = 5000
    tau: float = 0.6
    es_kind: str = "mse"
    base_seed: int = 1

    h_list: tuple[int, ...] = field(init=False)
    seeds: tuple[int, ...] = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "h_list", (2, self.hidden_size, 2 * self.hidden_size))
        object.__setattr__(self, "seeds", tuple(self.base_seed + k for k in range(5)))

    @property
    def n_in(self) -> int:
        return self.grid_rows * self.grid_cols

    @property
    def n_out(self) -> int:
        return len(self.letters)


@dataclass
class DatasetBundle:
    X_all: np.ndarray
    y_all: np.ndarray
    inst_all: np.ndarray
    X_train: np.ndarray
    y_train: np.ndarray
    Y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    Y_test: np.ndarray
    is_train: np.ndarray
    quality: dict[str, object]

    @property
    def n_fill(self) -> int:
        return int(self.quality["nfill"])


@dataclass
class TrainResult:
    epochs: int
    reached_target: bool
    history: dict[str, list[float]]


def read_dataset(path: Path, grid_rows: int = 7, grid_cols: int = 5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with path.open(encoding="utf-8-sig") as f:
        lines = [ln.strip() for ln in f if ln.strip()]

    block_size = 1 + grid_rows
    if len(lines) % block_size != 0:
        raise ValueError(f"Ожидалось число строк, кратное {block_size}, получено {len(lines)}")

    X, cls, inst = [], [], []
    valid_chars = {"#", "."}

    for block_idx, start in enumerate(range(0, len(lines), block_size), start=1):
        header = lines[start]
        parts = header.replace("@", " ", 1).split() if header.startswith("@") else []
        if len(parts) != 2 or not (parts[0].isdigit() and parts[1].isdigit()):
            raise ValueError(f"Блок №{block_idx}: ожидался заголовок вида '@ 1 3', найдено {header!r}")

        rows = lines[start + 1 : start + block_size]
        if len(rows) != grid_rows or any(
            len(r) != grid_cols or (set(r) - valid_chars) for r in rows
        ):
            raise ValueError(
                f"Блок №{block_idx} ({header}): нужно {grid_rows} строк по {grid_cols} символов '#' и '.'"
            )

        X.append([1.0 if ch == "#" else 0.0 for r in rows for ch in r])
        cls.append(int(parts[0]))
        inst.append(int(parts[1]))

    return np.asarray(X, dtype=float), np.asarray(cls, dtype=int) - 1, np.asarray(inst, dtype=int)


def one_hot(labels: np.ndarray, n_classes: int) -> np.ndarray:
    Y = np.zeros((len(labels), n_classes), dtype=float)
    Y[np.arange(len(labels)), labels] = 1.0
    return Y


def hamming_matrix(X: np.ndarray) -> np.ndarray:
    return (X[:, None, :] != X[None, :, :]).sum(axis=2)


def evaluate_dataset_quality(X: np.ndarray, y: np.ndarray, n_classes: int) -> dict[str, object]:
    D = hamming_matrix(X)
    iu = np.triu_indices(len(X), k=1)
    same_class = (y[:, None] == y[None, :])[iu]

    per_class = []
    for c in range(n_classes):
        idx = np.where(y == c)[0]
        sub = D[np.ix_(idx, idx)]
        per_class.append(float(sub[np.triu_indices(len(idx), k=1)].mean()))

    return {
        "nfill": int(X.sum()),
        "intra": float(D[iu][same_class].mean()),
        "inter": float(D[iu][~same_class].mean()),
        "per_class": per_class,
    }


def load_and_prepare_dataset(cfg: ExperimentConfig) -> DatasetBundle:
    X_all, y_all, inst_all = read_dataset(cfg.dataset_path, cfg.grid_rows, cfg.grid_cols)

    assert len(X_all) == 30, f"Нужно 30 объектов, а в файле {len(X_all)}"
    for c in range(cfg.n_out):
        assert sorted(inst_all[y_all == c].tolist()) == list(range(1, 11)), (
            f"У класса {c + 1} должны быть экземпляры 1..10"
        )

    is_train = inst_all <= cfg.train_max_inst
    X_train, y_train = X_all[is_train], y_all[is_train]
    X_test, y_test = X_all[~is_train], y_all[~is_train]

    return DatasetBundle(
        X_all=X_all,
        y_all=y_all,
        inst_all=inst_all,
        X_train=X_train,
        y_train=y_train,
        Y_train=one_hot(y_train, cfg.n_out),
        X_test=X_test,
        y_test=y_test,
        Y_test=one_hot(y_test, cfg.n_out),
        is_train=is_train,
        quality=evaluate_dataset_quality(X_all, y_all, cfg.n_out),
    )


def grid_text(x: np.ndarray, rows: int = 7, cols: int = 5) -> str:
    return "\n".join(
        "".join("█" if v else "·" for v in x[r * cols : (r + 1) * cols])
        for r in range(rows)
    )


def rows_to_vector(rows: list[str], grid_rows: int = 7, grid_cols: int = 5) -> np.ndarray | None:
    cleaned = [r.strip() for r in rows]
    valid_chars = {"#", "."}
    if len(cleaned) != grid_rows or any(
        len(r) != grid_cols or (set(r) - valid_chars) for r in cleaned
    ):
        return None
    return np.asarray([1.0 if ch == "#" else 0.0 for r in cleaned for ch in r], dtype=float)


def vec_to_rows(x: np.ndarray, grid_rows: int = 7, grid_cols: int = 5) -> list[str]:
    return ["".join("#" if v else "." for v in x[r * grid_cols : (r + 1) * grid_cols]) for r in range(grid_rows)]


def print_quality(q: dict[str, object], letters: tuple[str, ...]) -> None:
    print(f"Nfill (всего закрашенных клеток) = {q['nfill']}")
    print(f"Среднее расстояние Хэмминга внутри классов : {q['intra']:.2f}")
    print(f"Среднее расстояние Хэмминга между классами : {q['inter']:.2f}")
    for c, mean_dist in enumerate(q["per_class"]):
        note = "" if mean_dist >= 3 else "   <-- МЕНЬШЕ 3: экземпляры слишком похожи, перепиши их!"
        print(f"  класс {letters[c]}: внутри {mean_dist:.2f}{note}")
    if float(q["intra"]) < 3:
        print("ВНИМАНИЕ: общее внутриклассовое среднее < 3 — датасет нужно переделать.")


def init_params(n_h: int, seed: int, n_in: int = 35, n_out: int = 3) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    a1 = np.sqrt(6.0 / (n_in + n_h))
    a2 = np.sqrt(6.0 / (n_h + n_out))
    return {
        "W1": rng.uniform(-a1, a1, (n_h, n_in)),
        "T1": np.zeros(n_h, dtype=float),
        "W2": rng.uniform(-a2, a2, (n_out, n_h)),
        "T2": np.zeros(n_out, dtype=float),
    }


def count_params(params: dict[str, np.ndarray]) -> int:
    return sum(v.size for v in params.values())


def copy_params(params: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {k: v.copy() for k, v in params.items()}


def sigmoid(s: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(s, -60.0, 60.0)))


def softmax(s: np.ndarray) -> np.ndarray:
    shifted = s - s.max(axis=-1, keepdims=True)
    exp_s = np.exp(shifted)
    return exp_s / exp_s.sum(axis=-1, keepdims=True)


def forward(params: dict[str, np.ndarray], X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    h = sigmoid(X @ params["W1"].T - params["T1"])
    p = softmax(h @ params["W2"].T - params["T2"])
    return h, p


def predict_proba(params: dict[str, np.ndarray], X: np.ndarray) -> np.ndarray:
    return forward(params, X)[1]


def predict(params: dict[str, np.ndarray], X: np.ndarray) -> np.ndarray:
    return predict_proba(params, X).argmax(axis=-1)


def cross_entropy(params: dict[str, np.ndarray], X: np.ndarray, Y: np.ndarray) -> float:
    probs = predict_proba(params, X)
    return float(-np.mean(np.sum(Y * np.log(probs + 1e-12), axis=1)))


def squared_error(params: dict[str, np.ndarray], X: np.ndarray, Y: np.ndarray) -> float:
    probs = predict_proba(params, X)
    return float(np.mean(0.5 * np.sum((probs - Y) ** 2, axis=1)))


def epoch_error(params: dict[str, np.ndarray], X: np.ndarray, Y: np.ndarray, es_kind: str = "mse") -> float:
    if es_kind == "mse":
        return squared_error(params, X, Y)
    if es_kind == "ce":
        return cross_entropy(params, X, Y)
    raise ValueError(f"Неизвестный тип ошибки остановки: {es_kind!r}")


def backward(params: dict[str, np.ndarray], x: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
    h, p = forward(params, x)
    d2 = p - y
    d1 = (params["W2"].T @ d2) * h * (1.0 - h)
    return {
        "W1": np.outer(d1, x),
        "T1": -d1,
        "W2": np.outer(d2, h),
        "T2": -d2,
    }


def sgd_step(params: dict[str, np.ndarray], x: np.ndarray, y: np.ndarray, eta: float) -> None:
    grads = backward(params, x, y)
    for k in params:
        params[k] -= eta * grads[k]


def train(
    params: dict[str, np.ndarray],
    X: np.ndarray,
    Y: np.ndarray,
    seed: int,
    eta: float = 0.1,
    ee: float = 0.05,
    max_epochs: int = 5000,
    es_kind: str = "mse",
) -> TrainResult:
    rng = np.random.default_rng(seed + 1000)
    history: dict[str, list[float]] = {"Es": [], "CE": []}

    for ep in range(1, max_epochs + 1):
        for idx in rng.permutation(len(X)):
            sgd_step(params, X[idx], Y[idx], eta)

        es = epoch_error(params, X, Y, es_kind=es_kind)
        ce = cross_entropy(params, X, Y)
        history["Es"].append(es)
        history["CE"].append(ce)

        if es <= ee:
            return TrainResult(epochs=ep, reached_target=True, history=history)

    return TrainResult(epochs=max_epochs, reached_target=False, history=history)

def single_loss(params: dict[str, np.ndarray], x: np.ndarray, y: np.ndarray) -> float:
    _, p = forward(params, x)
    return float(-np.sum(y * np.log(p)))


def numeric_gradient(
    params: dict[str, np.ndarray],
    x: np.ndarray,
    y: np.ndarray,
    eps: float = 1e-5,
) -> dict[str, np.ndarray]:
    grads: dict[str, np.ndarray] = {}
    for key, arr in params.items():
        grad = np.zeros_like(arr)
        for idx in np.ndindex(arr.shape):
            old = arr[idx]
            arr[idx] = old + eps
            loss_plus = single_loss(params, x, y)
            arr[idx] = old - eps
            loss_minus = single_loss(params, x, y)
            arr[idx] = old
            grad[idx] = (loss_plus - loss_minus) / (2.0 * eps)
        grads[key] = grad
    return grads


def check_gradients(params: dict[str, np.ndarray], x: np.ndarray, y: np.ndarray) -> None:
    ana = backward(params, x, y)
    num = numeric_gradient(params, x, y)
    print("Проверка градиентов (аналитический vs численный):")
    for key in params:
        abs_err = float(np.abs(ana[key] - num[key]).max())
        rel_err = abs_err / float(np.abs(num[key]).max() + 1e-12)
        status = "OK" if rel_err < 1e-6 else "ОШИБКА!"
        print(f"  {key}: макс. |разница| = {abs_err:.2e}, относительная = {rel_err:.2e}   {status}")


def manual_step(
    params: dict[str, np.ndarray],
    x: np.ndarray,
    y: np.ndarray,
    eta: float,
) -> tuple[list[float], list[float], list[float], list[float], dict[str, np.ndarray]]:
    n_h, n_in = params["W1"].shape
    n_o = params["W2"].shape[0]

    s1 = [sum(params["W1"][j][i] * x[i] for i in range(n_in)) - params["T1"][j] for j in range(n_h)]
    h = [1.0 / (1.0 + np.exp(-s)) for s in s1]

    s2 = [sum(params["W2"][k][j] * h[j] for j in range(n_h)) - params["T2"][k] for k in range(n_o)]
    mx = max(s2)
    ex = [np.exp(s - mx) for s in s2]
    tot = sum(ex)
    p = [e / tot for e in ex]

    d2 = [p[k] - y[k] for k in range(n_o)]
    d1 = [sum(d2[k] * params["W2"][k][j] for k in range(n_o)) * h[j] * (1.0 - h[j]) for j in range(n_h)]

    updated = {
        "W2": np.array([[params["W2"][k][j] - eta * d2[k] * h[j] for j in range(n_h)] for k in range(n_o)]),
        "T2": np.array([params["T2"][k] + eta * d2[k] for k in range(n_o)]),
        "W1": np.array([[params["W1"][j][i] - eta * d1[j] * x[i] for i in range(n_in)] for j in range(n_h)]),
        "T1": np.array([params["T1"][j] + eta * d1[j] for j in range(n_h)]),
    }
    return h, p, d2, d1, updated


def accuracy(params: dict[str, np.ndarray], X: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean(predict(params, X) == y))


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for true_cls, pred_cls in zip(y_true, y_pred):
        cm[true_cls, pred_cls] += 1
    return cm


def confidence_stats(
    params: dict[str, np.ndarray],
    X: np.ndarray,
    y: np.ndarray,
) -> tuple[float | None, float | None]:
    probs = predict_proba(params, X)
    conf = probs.max(axis=1)
    is_correct = probs.argmax(axis=1) == y
    mean_ok = float(conf[is_correct].mean()) if is_correct.any() else None
    mean_bad = float(conf[~is_correct].mean()) if (~is_correct).any() else None
    return mean_ok, mean_bad


def add_noise(x: np.ndarray, m: int, rng: np.random.Generator) -> np.ndarray:
    noisy = x.copy()
    idx = rng.choice(len(x), size=m, replace=False)
    noisy[idx] = 1.0 - noisy[idx]
    return noisy


def noise_curve(
    params: dict[str, np.ndarray],
    X: np.ndarray,
    y: np.ndarray,
    m_max: int = 8,
    n_rep: int = 50,
    seed: int = 0,
    n_classes: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    acc_all = np.zeros(m_max + 1, dtype=float)
    acc_cls = np.zeros((m_max + 1, n_classes), dtype=float)

    for m in range(m_max + 1):
        per_sample = np.zeros(len(X), dtype=float)
        for i, x in enumerate(X):
            Xn = np.array([add_noise(x, m, rng) for _ in range(n_rep)])
            per_sample[i] = float(np.mean(predict(params, Xn) == y[i]))
        acc_all[m] = float(per_sample.mean())
        for c in range(n_classes):
            acc_cls[m, c] = float(per_sample[y == c].mean())

    return acc_all, acc_cls


def classify(
    params: dict[str, np.ndarray],
    rows: list[str],
    letters: tuple[str, ...],
    tau: float,
    title: str = "",
) -> None:
    x = rows_to_vector(rows)
    if x is None:
        print("Ошибка ввода: нужно 7 строк по 5 символов '#' и '.'")
        return

    probs = predict_proba(params, x)
    k = int(probs.argmax())
    print(f"=== {title} ===")
    print("Введённая сетка:")
    print(grid_text(x))
    for c, letter in enumerate(letters):
        print(f"  p{c + 1} ({letter}) = {probs[c]:.4f}")
    print(f"Класс: {letters[k]}")
    print(f"Уверенность: {probs[k]:.4f}")
    if probs[k] >= tau:
        print(f"Решение: {letters[k]}")
    else:
        print(f"Решение: не распознано (max p = {probs[k]:.4f} < τ = {tau})")
    print()


def reject_report(
    params: dict[str, np.ndarray],
    name: str,
    X: np.ndarray,
    tau: float,
    y: np.ndarray | None = None,
) -> None:
    probs = predict_proba(params, X)
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    rejected = conf < tau

    line = f"{name:<14}: всего {len(X)}, отвергнуто {int(rejected.sum())}"
    if y is None:
        line += " (буквы нет среди классов — верно классифицировать нельзя)"
    else:
        line += f", из них верно были бы классифицированы: {int((pred[rejected] == y[rejected]).sum())}"
    print(line)

def print_confusion(cm: np.ndarray, title: str, letters: tuple[str, ...]) -> None:
    print(title)
    print("       " + " ".join(f"{l:>4}" for l in letters) + "  <- ответ сети")
    for i, letter in enumerate(letters):
        print(f"  {letter:>3}  " + " ".join(f"{cm[i, j]:>4}" for j in range(len(letters))))


def print_table(headers: list[str], rows: list[list[object]]) -> None:
    cols = list(zip(*([headers] + rows)))
    widths = [max(len(str(v)) for v in col) for col in cols]
    fmt = lambda r: " | ".join(str(v).ljust(w) for v, w in zip(r, widths))
    print(fmt(headers))
    print("-+-".join("-" * w for w in widths))
    for r in rows:
        print(fmt(r))


def plot_confusion(cm: np.ndarray, letters: tuple[str, ...], title_suffix: str) -> None:
    fig, ax = plt.subplots(figsize=(4.5, 4))
    im = ax.imshow(cm, cmap="Blues")
    for i in range(len(letters)):
        for j in range(len(letters)):
            text_color = "white" if cm[i, j] > cm.max() / 2 else "black"
            ax.text(j, i, cm[i, j], ha="center", va="center", color=text_color, fontsize=14)
    ax.set_xticks(range(len(letters)))
    ax.set_xticklabels(letters)
    ax.set_yticks(range(len(letters)))
    ax.set_yticklabels(letters)
    ax.set_xlabel("Ответ сети")
    ax.set_ylabel("Истинная буква")
    ax.set_title(f"Матрица ошибок (тест)\n{title_suffix}", fontsize=10)
    plt.colorbar(im, ax=ax, fraction=0.046)
    plt.tight_layout()
    plt.savefig("fig_confusion.png", dpi=150)
    plt.show()


def plot_convergence(
    runs: dict[int, list[tuple[int, bool, float, TrainResult]]],
    h_list: tuple[int, ...],
    ee: float,
    title_suffix: str,
) -> None:
    palette = ["tab:blue", "tab:green", "tab:red"]
    colors = {h: c for h, c in zip(h_list, palette)}

    plt.figure(figsize=(8, 5))
    for h in h_list:
        hist = runs[h][0][3].history
        epochs_range = range(1, len(hist["Es"]) + 1)
        plt.plot(epochs_range, hist["Es"], color=colors[h], label=f"Es, H={h}")
        plt.plot(epochs_range, hist["CE"], color=colors[h], ls="--", label=f"CE, H={h}")
    plt.axhline(ee, color="gray", ls=":", label=f"Ee = {ee}")
    plt.yscale("log")
    plt.xlabel("Эпоха")
    plt.ylabel("Ошибка (лог. шкала)")
    plt.title(f"Сходимость обучения\n{title_suffix}", fontsize=11)
    plt.legend(ncol=2, fontsize=8)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("fig_convergence.png", dpi=150)
    plt.show()


def plot_epochs_scatter(
    runs: dict[int, list[tuple[int, bool, float, TrainResult]]],
    h_list: tuple[int, ...],
    title_suffix: str,
) -> None:
    palette = ["tab:blue", "tab:green", "tab:red"]
    colors = {h: c for h, c in zip(h_list, palette)}
    rng_j = np.random.default_rng(0)

    plt.figure(figsize=(6, 4.5))
    for xi, h in enumerate(h_list):
        ep = np.array([r[0] for r in runs[h]])
        okc = np.array([r[1] for r in runs[h]])
        jit = rng_j.uniform(-0.08, 0.08, len(ep))
        plt.scatter(xi + jit[okc], ep[okc], color=colors[h], s=50)
        plt.scatter(xi + jit[~okc], ep[~okc], color=colors[h], s=70, marker="x")
        plt.hlines(ep.mean(), xi - 0.2, xi + 0.2, color="black")
    plt.xticks(range(len(h_list)), [f"H={h}" for h in h_list])
    plt.ylabel("Число эпох")
    plt.grid(alpha=0.3)
    plt.title(f"Разброс числа эпох (5 запусков; × — критерий не достигнут)\n{title_suffix}", fontsize=10)
    plt.tight_layout()
    plt.savefig("fig_epochs_scatter.png", dpi=150)
    plt.show()


def plot_noise_curve(
    acc_all: np.ndarray,
    acc_cls: np.ndarray,
    m_max: int,
    letters: tuple[str, ...],
    title_suffix: str,
) -> None:
    plt.figure(figsize=(7, 4.5))
    x_vals = range(m_max + 1)
    plt.plot(x_vals, acc_all * 100, "k-o", lw=2.5, label="все классы")
    for c, letter in enumerate(letters):
        plt.plot(x_vals, acc_cls[:, c] * 100, "--s", label=f"класс {letter}")
    plt.axhline(80, color="gray", ls=":")
    plt.xlabel("Число испорченных клеток m")
    plt.ylabel("Accuracy, %")
    plt.ylim(0, 105)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.title(f"Устойчивость к шуму (тест, по 50 зашумлений)\n{title_suffix}", fontsize=10)
    plt.tight_layout()
    plt.savefig("fig_noise.png", dpi=150)
    plt.show()


def analyze_and_plot_weights(
    params: dict[str, np.ndarray],
    X_train: np.ndarray,
    y_train: np.ndarray,
    cfg: ExperimentConfig,
    title_suffix: str,
) -> None:
    W1, W2 = params["W1"], params["W2"]
    vmax = float(np.abs(W1).max())
    n_h = W1.shape[0]
    ncols = 3
    nrows = int(np.ceil(n_h / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.6 * nrows))
    axes_flat = np.atleast_1d(axes).ravel()

    im = None
    for j in range(n_h):
        im = axes_flat[j].imshow(
            W1[j].reshape(cfg.grid_rows, cfg.grid_cols),
            cmap="bwr",
            vmin=-vmax,
            vmax=vmax,
        )
        axes_flat[j].set_title(f"нейрон {j + 1}")
        axes_flat[j].set_xticks(range(cfg.grid_cols))
        axes_flat[j].set_xticklabels(range(1, cfg.grid_cols + 1))
        axes_flat[j].set_yticks(range(cfg.grid_rows))
        axes_flat[j].set_yticklabels(range(1, cfg.grid_rows + 1))

    for k in range(n_h, len(axes_flat)):
        axes_flat[k].axis("off")

    fig.suptitle(f"Карты весов скрытых нейронов (красный +, синий −)\n{title_suffix}", fontsize=11)
    if im is not None:
        fig.colorbar(im, ax=axes_flat.tolist(), fraction=0.025)
    plt.savefig("fig_weight_maps.png", dpi=150, bbox_inches="tight")
    plt.show()

    mean_img = np.array([X_train[y_train == c].mean(axis=0) for c in range(cfg.n_out)])
    distinct = mean_img - mean_img.mean(axis=0)

    print("Нейрон | работает на букву (по знакам выходных весов) | карта похожа на | 3 клетки с наибольшим |вес|")
    for j in range(n_h):
        rel = W2[:, j] - W2[:, j].mean()
        by_out = cfg.letters[int(rel.argmax())]
        against = cfg.letters[int(rel.argmin())]
        by_map = cfg.letters[int((distinct @ W1[j]).argmax())]
        top = np.argsort(-np.abs(W1[j]))[:3]
        cells = ", ".join(
            f"({t // cfg.grid_cols + 1},{t % cfg.grid_cols + 1}){'+' if W1[j][t] > 0 else '−'}{abs(W1[j][t]):.2f}"
            for t in top
        )
        print(
            f"  {j + 1}    | за {by_out}, против {against}  "
            f"(веса на выход: {np.round(W2[:, j], 2)}) | {by_map} | {cells}"
        )
    print("(строка, столбец) нумеруются с 1")


def analyze_uncertain_examples(
    params: dict[str, np.ndarray],
    data: DatasetBundle,
    cfg: ExperimentConfig,
    title_suffix: str,
) -> None:
    probs_te = predict_proba(params, data.X_test)
    conf = probs_te.max(axis=1)
    worst = np.argsort(conf)[:3]
    test_idx = np.where(~data.is_train)[0]

    fig, axes = plt.subplots(1, 3, figsize=(10, 4.4))
    for ax, i in zip(axes, worst):
        ax.imshow(data.X_test[i].reshape(cfg.grid_rows, cfg.grid_cols), cmap="Greys", vmin=0, vmax=1)
        ax.set_xticks([])
        ax.set_yticks([])
        pr = "  ".join(f"{cfg.letters[c]}={probs_te[i, c]:.3f}" for c in range(cfg.n_out))
        inst_num = data.inst_all[test_idx[i]]
        pred_letter = cfg.letters[int(probs_te[i].argmax())]
        true_letter = cfg.letters[int(data.y_test[i])]
        ax.set_title(f"истина {true_letter} (экз. {inst_num}), ответ {pred_letter}\n{pr}", fontsize=9)

    fig.suptitle(f"Три самых неуверенных тестовых примера\n{title_suffix}", fontsize=11)
    plt.tight_layout()
    plt.savefig("fig_uncertain.png", dpi=150)
    plt.show()

    for i in worst:
        inst_num = data.inst_all[test_idx[i]]
        true_letter = cfg.letters[int(data.y_test[i])]
        print(f"Истина {true_letter}, экземпляр №{inst_num}; уверенность {conf[i]:.4f}")
        print(grid_text(data.X_test[i], cfg.grid_rows, cfg.grid_cols))
        print("   p =", ", ".join(f"p({cfg.letters[c]}) = {probs_te[i, c]:.4f}" for c in range(cfg.n_out)), "\n")

def run_gradient_and_step_checks(cfg: ExperimentConfig, data: DatasetBundle) -> None:
    x0, y0 = data.X_train[0], data.Y_train[0]
    p_chk = init_params(cfg.hidden_size, cfg.base_seed, cfg.n_in, cfg.n_out)

    check_gradients(p_chk, x0, y0)

    h, p, d2, d1, updated = manual_step(p_chk, x0, y0, cfg.eta)
    np.set_printoptions(precision=4, suppress=True)
    print("\nШаг обучения вручную на примере: класс", cfg.letters[int(data.y_train[0])], ", экземпляр 1")
    print("  выходы скрытого слоя h =", np.array(h))
    print("  вероятности p =", np.array(p), "(цель y =", y0, ")")
    print("  ошибка выхода δ2 = p−y =", np.array(d2))
    print("  ошибка скрытого δ1 =", np.array(d1))
    print("  потеря до шага  CE = %.5f" % single_loss(p_chk, x0, y0))

    p_copy = copy_params(p_chk)
    sgd_step(p_copy, x0, y0, cfg.eta)
    max_diff = max(float(np.abs(updated[k] - p_copy[k]).max()) for k in updated)
    print(" макс. расхождение с sgd_step = %.1e" % max_diff)
    print(" потеря после шага CE = %.5f (должна стать меньше)" % single_loss(updated, x0, y0))


def run_base_model(cfg: ExperimentConfig, data: DatasetBundle, title_suffix: str) -> dict[str, np.ndarray]:
    net = init_params(cfg.hidden_size, cfg.base_seed, cfg.n_in, cfg.n_out)
    res = train(
        net,
        data.X_train,
        data.Y_train,
        seed=cfg.base_seed,
        eta=cfg.eta,
        ee=cfg.ee,
        max_epochs=cfg.max_epochs,
        es_kind=cfg.es_kind,
    )

    acc_tr = accuracy(net, data.X_train, data.y_train)
    acc_te = accuracy(net, data.X_test, data.y_test)
    status_msg = f"критерий Es ≤ {cfg.ee:.2f} достигнут" if res.reached_target else "критерий НЕ достигнут, остановка по лимиту"
    print(f"Эпох: {res.epochs}  ({status_msg})")
    print(f"Итоговая Es = {res.history['Es'][-1]:.4f},  CE = {res.history['CE'][-1]:.4f}")
    print(f"Accuracy: обучение = {acc_tr * 100:.1f}%,  тест = {acc_te * 100:.1f}%")

    c_ok, c_bad = confidence_stats(net, data.X_test, data.y_test)
    ok_str = f"{c_ok:.4f}" if c_ok is not None else "нет"
    bad_str = f"{c_bad:.4f}" if c_bad is not None else "нет (ошибок нет)"
    print(f"Средняя уверенность на тесте: верные = {ok_str},  неверные = {bad_str}")

    cm_tr = confusion_matrix(data.y_train, predict(net, data.X_train), cfg.n_out)
    cm_te = confusion_matrix(data.y_test, predict(net, data.X_test), cfg.n_out)
    print()
    print_confusion(cm_tr, "Матрица ошибок — ОБУЧЕНИЕ (строки: истина, столбцы: ответ сети)", cfg.letters)
    print()
    print_confusion(cm_te, "Матрица ошибок — ТЕСТ", cfg.letters)

    plot_confusion(cm_te, cfg.letters, title_suffix)
    return net


def run_architecture_sweep(cfg: ExperimentConfig, data: DatasetBundle, title_suffix: str) -> None:
    runs: dict[int, list[tuple[int, bool, float, TrainResult]]] = {}

    for h in cfg.h_list:
        runs[h] = []
        for seed in cfg.seeds:
            pn = init_params(h, seed, cfg.n_in, cfg.n_out)
            res = train(
                pn,
                data.X_train,
                data.Y_train,
                seed=seed,
                eta=cfg.eta,
                ee=cfg.ee,
                max_epochs=cfg.max_epochs,
                es_kind=cfg.es_kind,
            )
            acc_te = accuracy(pn, data.X_test, data.y_test)
            runs[h].append((res.epochs, res.reached_target, acc_te, res))
            crit_text = "да" if res.reached_target else "НЕТ"
            print(f"H={h:2d} seed={seed}: эпох={res.epochs:4d}, критерий={crit_text}, тест={acc_te * 100:.1f}%")

    headers = [
        "H",
        "параметров",
        "эпохи (среднее)",
        "эпохи (min–max)",
        "тест acc, % (среднее)",
        "тест acc, % (min–max)",
        "не достигли Ee (из 5)",
    ]
    table_rows: list[list[object]] = []
    for h in cfg.h_list:
        ep = np.array([r[0] for r in runs[h]])
        acc = np.array([r[2] for r in runs[h]]) * 100.0
        not_reached = sum(1 for r in runs[h] if not r[1])
        table_rows.append([
            h,
            count_params(init_params(h, 0, cfg.n_in, cfg.n_out)),
            f"{ep.mean():.1f}",
            f"{ep.min()}–{ep.max()}",
            f"{acc.mean():.1f}",
            f"{acc.min():.1f}–{acc.max():.1f}",
            not_reached,
        ])

    print()
    print_table(headers, table_rows)
    plot_convergence(runs, cfg.h_list, cfg.ee, title_suffix)
    plot_epochs_scatter(runs, cfg.h_list, title_suffix)


def run_noise_experiment(net: dict[str, np.ndarray], cfg: ExperimentConfig, data: DatasetBundle, title_suffix: str) -> None:
    acc_all, acc_cls = noise_curve(
        net,
        data.X_test,
        data.y_test,
        m_max=cfg.m_max,
        n_rep=50,
        seed=0,
        n_classes=cfg.n_out,
    )

    print("m | accuracy общая | " + " | ".join(cfg.letters))
    for m in range(cfg.m_max + 1):
        cls_cells = " | ".join(f"{acc_cls[m, c] * 100:5.1f}%" for c in range(cfg.n_out))
        print(f"{m} | {acc_all[m] * 100:6.1f}%       | {cls_cells}")

    below = np.where(acc_all < 0.8)[0]
    if len(below):
        print(f"\nНаименьшее m, при котором accuracy < 80%:  m = {below[0]}")
    else:
        print(f"\nДо m = {cfg.m_max} accuracy не опускается ниже 80%")

    plot_noise_curve(acc_all, acc_cls, cfg.m_max, cfg.letters, title_suffix)


def main(cfg: ExperimentConfig | None = None) -> None:
    cfg = cfg or ExperimentConfig()
    data = load_and_prepare_dataset(cfg)
    title_suffix = f"{cfg.surname}, вариант {cfg.variant_no}, Nfill={data.n_fill}"

    print(f"Обучающая: {len(data.X_train)} объектов, тестовая: {len(data.X_test)} объектов\n")
    print_quality(data.quality, cfg.letters)
    print(f"\nПервый объект (класс {cfg.letters[int(data.y_all[0])]}, экз. {data.inst_all[0]}) — сверь с листом:")
    print(grid_text(data.X_all[0], cfg.grid_rows, cfg.grid_cols))

    run_gradient_and_step_checks(cfg, data)
    net = run_base_model(cfg, data, title_suffix)
    run_architecture_sweep(cfg, data, title_suffix)
    run_noise_experiment(net, cfg, data, title_suffix)
    analyze_and_plot_weights(net, data.X_train, data.y_train, cfg, title_suffix)
    analyze_uncertain_examples(net, data, cfg, title_suffix)


if __name__ == "__main__":
    main()