import os
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False

SURNAME = "Заруцкий"
H_VAR = 6
ETA = 0.20
M_MAX = 6
EE = 0.05
MAX_EPOCHS = 5000
TAU = 0.6
CLASS_NAMES = {1: "З", 2: "А", 3: "Р"}
DATASET_FILE = "dataset.txt"


def load_dataset(filename=DATASET_FILE):
    with open(filename, "r", encoding="utf-8") as f:
        lines = [line.rstrip("\n") for line in f if line.strip() != ""]

    objects = []
    idx = 0
    while idx < len(lines):
        header = lines[idx].strip().split()
        cls_id = int(header[0])
        inst_id = int(header[1])
        grid_lines = lines[idx + 1: idx + 8]
        assert len(grid_lines) == 7
        vec = []
        for row in grid_lines:
            assert len(row) == 5
            for ch in row:
                vec.append(1.0 if ch == "#" else 0.0)
        objects.append({
            "class": cls_id,
            "instance": inst_id,
            "vec": np.array(vec, dtype=np.float64),
            "grid": grid_lines
        })
        idx += 8
    return objects


def hamming_dist(v1, v2):
    return int(np.sum(np.abs(v1 - v2)))


def check_dataset_quality(objects):
    Nfill = int(sum(np.sum(obj["vec"]) for obj in objects))
    within = {c: [] for c in [1, 2, 3]}
    between = []

    for i in range(len(objects)):
        for j in range(i + 1, len(objects)):
            d = hamming_dist(objects[i]["vec"], objects[j]["vec"])
            if objects[i]["class"] == objects[j]["class"]:
                within[objects[i]["class"]].append(d)
            else:
                between.append(d)

    all_within = [d for c in [1, 2, 3] for d in within[c]]
    mean_within = float(np.mean(all_within))
    mean_between = float(np.mean(between))

    print("=" * 70)
    print(f"ПРОВЕРКА ДАТАСЕТА (Фамилия: {SURNAME})")
    print(f"Общее число объектов: {len(objects)}")
    print(f"Общее число закрашенных клеток Nfill = {Nfill}")
    for c in [1, 2, 3]:
        print(f"  Класс {c} ({CLASS_NAMES[c]}): среднее внутриклассовое расстояние Хэмминга = {np.mean(within[c]):.2f}")
    print(f"Среднее внутриклассовое расстояние Хэмминга:  {mean_within:.2f}")
    print(f"Среднее межклассовое расстояние Хэмминга:    {mean_between:.2f}")
    if mean_within < 3.0:
        print("ВНИМАНИЕ: внутриклассовое среднее < 3!")
    else:
        print("Качество датасета удовлетворяет требованию (>= 3).")
    print("=" * 70)
    return Nfill, mean_within, mean_between


def split_train_test(objects):
    train_objs = [o for o in objects if o["instance"] <= 7]
    test_objs = [o for o in objects if o["instance"] >= 8]
    X_train = np.array([o["vec"] for o in train_objs])
    y_train = np.array([o["class"] - 1 for o in train_objs], dtype=int)
    X_test = np.array([o["vec"] for o in test_objs])
    y_test = np.array([o["class"] - 1 for o in test_objs], dtype=int)
    return train_objs, test_objs, X_train, y_train, X_test, y_test


def sigmoid(z):
    z = np.clip(z, -50, 50)
    return 1.0 / (1.0 + np.exp(-z))


def softmax(z):
    z = z - np.max(z)
    exp_z = np.exp(z)
    return exp_z / np.sum(exp_z)


class MLP35H3:
    def __init__(self, hidden_size=6, seed=42):
        self.H = hidden_size
        self.rng = np.random.default_rng(seed)
        scale1 = math.sqrt(2.0 / (35 + self.H))
        scale2 = math.sqrt(2.0 / (self.H + 3))
        self.W1 = self.rng.normal(0, scale1, size=(self.H, 35))
        self.b1 = np.zeros(self.H)
        self.W2 = self.rng.normal(0, scale2, size=(3, self.H))
        self.b2 = np.zeros(3)
        self.history_es = []
        self.history_ce = []
        self.epochs_trained = 0

    def num_params(self):
        return 35 * self.H + self.H + self.H * 3 + 3

    def forward(self, x):
        z1 = self.W1 @ x + self.b1
        h = sigmoid(z1)
        z2 = self.W2 @ h + self.b2
        p = softmax(z2)
        return h, p

    def predict_proba(self, X):
        probs = []
        for x in X:
            _, p = self.forward(x)
            probs.append(p)
        return np.array(probs)

    def predict(self, X):
        probs = self.predict_proba(X)
        return np.argmax(probs, axis=1)

    def evaluate_errors(self, X, y):
        N = len(X)
        es_sum = 0.0
        ce_sum = 0.0
        for x, target in zip(X, y):
            _, p = self.forward(x)
            t = np.zeros(3)
            t[target] = 1.0
            mse = 0.5 * np.sum((p - t) ** 2)
            ce = -math.log(max(p[target], 1e-12))
            es_sum += mse
            ce_sum += ce
        return es_sum / N, ce_sum / N

    def fit(self, X, y, eta=0.20, Ee=0.05, max_epochs=5000, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        N = len(X)
        self.history_es = []
        self.history_ce = []

        for epoch in range(1, max_epochs + 1):
            order = self.rng.permutation(N)
            for idx in order:
                x = X[idx]
                target = y[idx]
                t = np.zeros(3)
                t[target] = 1.0

                z1 = self.W1 @ x + self.b1
                h = sigmoid(z1)
                z2 = self.W2 @ h + self.b2
                p = softmax(z2)

                delta2 = p - t
                delta1 = (self.W2.T @ delta2) * h * (1.0 - h)

                self.W2 -= eta * np.outer(delta2, h)
                self.b2 -= eta * delta2
                self.W1 -= eta * np.outer(delta1, x)
                self.b1 -= eta * delta1

            es, ce = self.evaluate_errors(X, y)
            self.history_es.append(es)
            self.history_ce.append(ce)
            self.epochs_trained = epoch

            if es <= Ee:
                break

        return {
            "epochs": self.epochs_trained,
            "es": self.history_es[-1],
            "ce": self.history_ce[-1],
            "converged": self.history_es[-1] <= Ee
        }


def confusion_matrix(y_true, y_pred):
    cm = np.zeros((3, 3), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def accuracy(y_true, y_pred):
    return float(np.mean(np.array(y_true) == np.array(y_pred)))


def print_grid(vec, title=""):
    if title:
        print(title)
    arr = np.array(vec).reshape(7, 5)
    for row in arr:
        print("".join("#" if v > 0.5 else "." for v in row))


def make_title(Nfill):
    return f"{SURNAME}, Nfill={Nfill}"


def main():
    if not os.path.exists(DATASET_FILE):
        raise FileNotFoundError(f"Не найден файл {DATASET_FILE}")

    objects = load_dataset(DATASET_FILE)
    Nfill, mean_within, mean_between = check_dataset_quality(objects)
    train_objs, test_objs, X_train, y_train, X_test, y_test = split_train_test(objects)

    print(f"\nОбучающая выборка: {len(X_train)} объектов; Тестовая выборка: {len(X_test)} объектов.")

    print("\n" + "=" * 70)
    print(f"БАЗОВЫЙ ЭКСПЕРИМЕНТ (H = {H_VAR}, eta = {ETA})")
    print("=" * 70)
    base_net = MLP35H3(hidden_size=H_VAR, seed=42)
    base_res = base_net.fit(X_train, y_train, eta=ETA, Ee=EE, max_epochs=MAX_EPOCHS)

    pred_train = base_net.predict(X_train)
    pred_test = base_net.predict(X_test)
    acc_train = accuracy(y_train, pred_train)
    acc_test = accuracy(y_test, pred_test)
    cm_train = confusion_matrix(y_train, pred_train)
    cm_test = confusion_matrix(y_test, pred_test)

    probs_test = base_net.predict_proba(X_test)
    max_probs_test = np.max(probs_test, axis=1)
    correct_mask = (pred_test == y_test)
    conf_correct = float(np.mean(max_probs_test[correct_mask])) if np.any(correct_mask) else 0.0
    conf_incorrect = float(np.mean(max_probs_test[~correct_mask])) if np.any(~correct_mask) else 0.0

    print(f"Эпох обучения: {base_res['epochs']}")
    print(f"Итоговая Es (MSE): {base_res['es']:.5f} (критерий <= {EE})")
    print(f"Итоговая CE:       {base_res['ce']:.5f}")
    print(f"Accuracy на обучении: {acc_train*100:.2f}%")
    print(f"Accuracy на тесте:    {acc_test*100:.2f}%")
    print("Матрица ошибок (обучение):")
    print(cm_train)
    print("Матрица ошибок (тест):")
    print(cm_test)
    print(f"Средняя уверенность на верно классифицированных тестовых:   {conf_correct:.4f}")
    print(f"Средняя уверенность на неверно классифицированных тестовых: {conf_incorrect:.4f}")

    print("\n" + "=" * 70)
    print("ИССЛЕДОВАНИЕ СКРЫТОГО СЛОЯ (H ∈ {2, 6, 12}, 5 запусков)")
    print("=" * 70)
    H_list = [2, H_VAR, 2 * H_VAR]
    seeds = [101, 102, 103, 104, 105]
    h_stats = {}
    h_histories_for_plot = {}

    for H in H_list:
        epochs_list = []
        test_acc_list = []
        not_converged = 0
        for s in seeds:
            net = MLP35H3(hidden_size=H, seed=s)
            res = net.fit(X_train, y_train, eta=ETA, Ee=EE, max_epochs=MAX_EPOCHS, seed=s)
            preds = net.predict(X_test)
            acc_t = accuracy(y_test, preds)
            epochs_list.append(res["epochs"])
            test_acc_list.append(acc_t)
            if not res["converged"]:
                not_converged += 1
            if s == seeds[0]:
                h_histories_for_plot[H] = (net.history_es, net.history_ce)

        h_stats[H] = {
            "params": 39 * H + 3,
            "ep_mean": np.mean(epochs_list),
            "ep_min": np.min(epochs_list),
            "ep_max": np.max(epochs_list),
            "acc_mean": np.mean(test_acc_list),
            "acc_min": np.min(test_acc_list),
            "acc_max": np.max(test_acc_list),
            "not_conv": not_converged,
            "epochs_all": epochs_list
        }
        st = h_stats[H]
        print(f"H={H:2d} | параметров={st['params']:3d} | "
              f"эпох: сред={st['ep_mean']:.1f} ({st['ep_min']}-{st['ep_max']}) | "
              f"test_acc: сред={st['acc_mean']*100:.1f}% ({st['acc_min']*100:.1f}%-{st['acc_max']*100:.1f}%) | "
              f"не достигли критерия: {st['not_conv']}")

    print("\n" + "=" * 70)
    print("УСТОЙЧИВОСТЬ К ШУМУ (инверсия m случайных клеток, 50 испытаний)")
    print("=" * 70)
    rng_noise = np.random.default_rng(777)
    noise_trials = 50
    m_values = list(range(0, M_MAX + 1))
    acc_by_m = []
    acc_class_by_m = {0: [], 1: [], 2: []}

    for m in m_values:
        all_correct = []
        class_correct = {0: [], 1: [], 2: []}
        for i, x in enumerate(X_test):
            y_true = y_test[i]
            for _ in range(noise_trials):
                x_noisy = x.copy()
                if m > 0:
                    flip_idx = rng_noise.choice(35, size=m, replace=False)
                    x_noisy[flip_idx] = 1.0 - x_noisy[flip_idx]
                _, p = base_net.forward(x_noisy)
                pred = int(np.argmax(p))
                ok = int(pred == y_true)
                all_correct.append(ok)
                class_correct[y_true].append(ok)
        acc_m = float(np.mean(all_correct))
        acc_by_m.append(acc_m)
        for c in [0, 1, 2]:
            acc_class_by_m[c].append(float(np.mean(class_correct[c])))
        print(f"m={m}: средняя accuracy = {acc_m*100:.2f}% | "
              f"З={acc_class_by_m[0][-1]*100:.1f}%, "
              f"А={acc_class_by_m[1][-1]*100:.1f}%, "
              f"Р={acc_class_by_m[2][-1]*100:.1f}%")

    m_below_80 = None
    for m, a in zip(m_values, acc_by_m):
        if a < 0.80:
            m_below_80 = m
            break
    print(f"Наименьшее m, при котором accuracy < 80%: {m_below_80}")

    print("\n" + "=" * 70)
    print("КАРТЫ ВЕСОВ СКРЫТЫХ НЕЙРОНОВ")
    print("=" * 70)
    templates = {}
    for c in [0, 1, 2]:
        templates[c] = np.mean(X_train[y_train == c], axis=0)

    fig_w, axes_w = plt.subplots(2, 3, figsize=(12, 8))
    axes_w = axes_w.flatten()
    for j in range(H_VAR):
        w = base_net.W1[j].reshape(7, 5)
        vmax = np.max(np.abs(w)) + 1e-9
        im = axes_w[j].imshow(w, cmap="coolwarm", vmin=-vmax, vmax=vmax, aspect="auto")
        axes_w[j].set_title(f"Нейрон {j+1}")
        axes_w[j].set_xticks(range(5))
        axes_w[j].set_yticks(range(7))
        axes_w[j].set_xticklabels(range(1, 6))
        axes_w[j].set_yticklabels(range(1, 8))
        plt.colorbar(im, ax=axes_w[j], fraction=0.046)

        corrs = {c: float(np.dot(base_net.W1[j], templates[c])) for c in [0, 1, 2]}
        best_c = max(corrs, key=corrs.get)
        letter = CLASS_NAMES[best_c + 1]

        flat_abs = np.abs(base_net.W1[j])
        top_idx = np.argsort(flat_abs)[::-1][:3]
        top_coords = [f"({idx//5 + 1},{idx%5 + 1}): {base_net.W1[j][idx]:+.3f}" for idx in top_idx]
        print(f"Скрытый нейрон {j+1}: работает на букву «{letter}» (корреляции: "
              f"З={corrs[0]:.2f}, А={corrs[1]:.2f}, Р={corrs[2]:.2f})")
        print(f"   Наибольшие по модулю веса: {', '.join(top_coords)}")

    fig_w.suptitle(f"Карты весов скрытых нейронов ({make_title(Nfill)})")
    fig_w.tight_layout()
    fig_w.savefig("plot_weight_maps.png", dpi=150)
    plt.close(fig_w)

    print("\n" + "=" * 70)
    print("ТРИ САМЫХ НЕУВЕРЕННЫХ ТЕСТОВЫХ ПРИМЕРА")
    print("=" * 70)
    confidences = np.max(probs_test, axis=1)
    uncertain_idx = np.argsort(confidences)[:3]

    fig_u, axes_u = plt.subplots(1, 3, figsize=(12, 4))
    for k, idx in enumerate(uncertain_idx):
        obj = test_objs[idx]
        p = probs_test[idx]
        print(f"\nПример #{k+1}: класс {obj['class']} ({CLASS_NAMES[obj['class']]}), "
              f"экземпляр №{obj['instance']}, уверенность={p.max():.4f}")
        print_grid(obj["vec"])
        print(f"   p(З)={p[0]:.4f}, p(А)={p[1]:.4f}, p(Р)={p[2]:.4f}")

        axes_u[k].imshow(np.array(obj["vec"]).reshape(7, 5), cmap="Greys", vmin=0, vmax=1)
        axes_u[k].set_title(f"Ист: {CLASS_NAMES[obj['class']]}№{obj['instance']}\n"
                            f"p=[{p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f}]")
        axes_u[k].set_xticks(range(5))
        axes_u[k].set_yticks(range(7))
    fig_u.suptitle(f"Три самых неуверенных тестовых примера ({make_title(Nfill)})")
    fig_u.tight_layout()
    fig_u.savefig("plot_uncertain_examples.png", dpi=150)
    plt.close(fig_u)

    print("\n" + "=" * 70)
    print("КРОСС-ТЕСТ НА ЧУЖОМ ПОЧЕРКЕ (6 примеров)")
    print("=" * 70)
    alien_handwriting_str = [
        (0, ["#####", "....#", "....#", "..###", "....#", "....#", "#####"]),
        (0, [".####", "....#", "....#", ".####", "....#", "....#", "#####"]),
        (1, ["..#..", "..#..", ".#.#.", ".#.#.", "#####", "#...#", "#...#"]),
        (1, [".#...", ".#...", "#.#..", "#####", "#...#", "#...#", "....."]),
        (2, ["####.", "#...#", "#...#", "####.", "#....", "#....", "#...."]),
        (2, ["#####", "#...#", "#...#", "####.", "#....", "#....", "#...."]),
    ]
    alien_vecs = []
    alien_y = []
    for cls_idx, rows in alien_handwriting_str:
        v = np.array([1.0 if ch == "#" else 0.0 for r in rows for ch in r])
        alien_vecs.append(v)
        alien_y.append(cls_idx)
    alien_vecs = np.array(alien_vecs)
    alien_y = np.array(alien_y)

    alien_pred = base_net.predict(alien_vecs)
    alien_probs = base_net.predict_proba(alien_vecs)
    alien_acc = accuracy(alien_y, alien_pred)
    print(f"Accuracy на чужом почерке: {alien_acc*100:.2f}% (на своём тесте: {acc_test*100:.2f}%)")
    for i in range(6):
        print(f"  Пример {i+1}: ист={CLASS_NAMES[alien_y[i]+1]}, пред={CLASS_NAMES[alien_pred[i]+1]}, "
              f"p={[round(float(x), 4) for x in alien_probs[i]]}")

    print("\n" + "=" * 70)
    print(f"«ЧУЖАЯ» БУКВА (П) И ПОРОГ ОТКАЗА tau = {TAU}")
    print("=" * 70)
    alien_letter_rows = [
        "#####",
        "#...#",
        "#...#",
        "#...#",
        "#...#",
        "#...#",
        "#...#"
    ]
    alien_letter_vec = np.array([1.0 if ch == "#" else 0.0 for r in alien_letter_rows for ch in r])
    p_alien_letter = base_net.predict_proba(alien_letter_vec[None, :])[0]
    pred_alien_letter = int(np.argmax(p_alien_letter))
    print_grid(alien_letter_vec, "Сетка «чужой» буквы П:")
    print(f"Сеть отнесла «П» к классу: {CLASS_NAMES[pred_alien_letter+1]} "
          f"с вероятностью {p_alien_letter[pred_alien_letter]:.4f}")
    print(f"Вероятности: З={p_alien_letter[0]:.4f}, А={p_alien_letter[1]:.4f}, Р={p_alien_letter[2]:.4f}")

    def rejection_stats(probs, y_true):
        preds = np.argmax(probs, axis=1)
        max_p = np.max(probs, axis=1)
        rejected = max_p < TAU
        n_rej = int(np.sum(rejected))
        if y_true is not None:
            correct_if_not_rej = int(np.sum(rejected & (preds == y_true)))
        else:
            correct_if_not_rej = None
        return n_rej, correct_if_not_rej, rejected

    rej_test, corr_test, _ = rejection_stats(probs_test, y_test)
    rej_ah, corr_ah, _ = rejection_stats(alien_probs, alien_y)
    rej_al = 1 if np.max(p_alien_letter) < TAU else 0

    print(f"Отвергнуто на тестовой выборке: {rej_test} из {len(y_test)}, "
          f"из них были бы верны: {corr_test}")
    print(f"Отвергнуто на чужом почерке:    {rej_ah} из {len(alien_y)}, "
          f"из них были бы верны: {corr_ah}")
    print(f"«Чужая» буква П отвергнута:     {rej_al} из 1")

    fig1, ax1 = plt.subplots(figsize=(10, 6))
    colors = {2: "tab:blue", 6: "tab:orange", 12: "tab:green"}
    for H in H_list:
        es_hist, ce_hist = h_histories_for_plot[H]
        epochs_axis = np.arange(1, len(es_hist) + 1)
        ax1.semilogy(epochs_axis, es_hist, linestyle="-", color=colors[H],
                     label=f"H={H} Es (MSE)")
        ax1.semilogy(epochs_axis, ce_hist, linestyle="--", color=colors[H],
                     label=f"H={H} CE")
    ax1.set_xlabel("Эпоха")
    ax1.set_ylabel("Ошибка (лог. шкала)")
    ax1.set_title(f"Сходимость Es и CE ({make_title(Nfill)})")
    ax1.grid(True, which="both", ls="--", alpha=0.5)
    ax1.legend()
    fig1.tight_layout()
    fig1.savefig("plot_convergence.png", dpi=150)
    plt.close(fig1)

    fig2, ax2 = plt.subplots(figsize=(8, 5))
    for i, H in enumerate(H_list):
        ep_vals = h_stats[H]["epochs_all"]
        x_jitter = np.full(len(ep_vals), i + 1) + np.linspace(-0.1, 0.1, len(ep_vals))
        ax2.scatter(x_jitter, ep_vals, s=70, color=colors[H], alpha=0.8)
        ax2.hlines(h_stats[H]["ep_mean"], i + 0.7, i + 1.3, colors="black", linestyles="dashed")
    ax2.set_xticks([1, 2, 3])
    ax2.set_xticklabels([f"H={h}" for h in H_list])
    ax2.set_ylabel("Число эпох")
    ax2.set_title(f"Разброс числа эпох по 5 запускам ({make_title(Nfill)})")
    ax2.grid(True, ls="--", alpha=0.5)
    fig2.tight_layout()
    fig2.savefig("plot_epochs_scatter.png", dpi=150)
    plt.close(fig2)

    fig3, ax3 = plt.subplots(figsize=(6, 5))
    im3 = ax3.imshow(cm_test, cmap="Blues")
    ax3.set_xticks([0, 1, 2])
    ax3.set_yticks([0, 1, 2])
    ax3.set_xticklabels(["З", "А", "Р"])
    ax3.set_yticklabels(["З", "А", "Р"])
    ax3.set_xlabel("Предсказанный класс")
    ax3.set_ylabel("Истинный класс")
    ax3.set_title(f"Матрица ошибок (тест) ({make_title(Nfill)})")
    for i in range(3):
        for j in range(3):
            ax3.text(j, i, str(cm_test[i, j]), ha="center", va="center",
                     color="white" if cm_test[i, j] > cm_test.max() / 2 else "black",
                     fontsize=14)
    fig3.tight_layout()
    fig3.savefig("plot_confusion_matrix.png", dpi=150)
    plt.close(fig3)

    fig4, ax4 = plt.subplots(figsize=(8, 5))
    ax4.plot(m_values, [a * 100 for a in acc_by_m], "ko-", linewidth=2, label="Общая accuracy")
    ax4.plot(m_values, [a * 100 for a in acc_class_by_m[0]], "b--s", label="Класс З")
    ax4.plot(m_values, [a * 100 for a in acc_class_by_m[1]], "r--o", label="Класс А")
    ax4.plot(m_values, [a * 100 for a in acc_class_by_m[2]], "g--^", label="Класс Р")
    ax4.axhline(80, color="gray", linestyle=":", label="Порог 80%")
    ax4.set_xlabel("Число инвертированных клеток m")
    ax4.set_ylabel("Accuracy, %")
    ax4.set_title(f"Устойчивость к шуму ({make_title(Nfill)})")
    ax4.grid(True, ls="--", alpha=0.5)
    ax4.legend()
    fig4.tight_layout()
    fig4.savefig("plot_noise_robustness.png", dpi=150)
    plt.close(fig4)

    print("\n" + "=" * 70)
    print("РЕЖИМ ФУНКЦИОНИРОВАНИЯ (ДЕМОНСТРАЦИЯ)")
    print("=" * 70)

    def inference_demo(vec, desc=""):
        print(f"\n--- {desc} ---")
        print_grid(vec, "Введённая сетка:")
        _, p = base_net.forward(vec)
        pred = int(np.argmax(p))
        conf = float(p[pred])
        decision = CLASS_NAMES[pred + 1] if conf >= TAU else "не распознано"
        print(f"p1(З)={p[0]:.4f}, p2(А)={p[1]:.4f}, p3(Р)={p[2]:.4f}")
        print(f"Класс: {CLASS_NAMES[pred+1]}; уверенность: {conf:.4f}; итог (tau={TAU}): {decision}")

    for i in [0, 7, 14]:
        inference_demo(train_objs[i]["vec"],
                       f"Обучающий пример: {CLASS_NAMES[train_objs[i]['class']]} №{train_objs[i]['instance']}")

    for i in [0, 3, 6]:
        inference_demo(test_objs[i]["vec"],
                       f"Тестовый пример: {CLASS_NAMES[test_objs[i]['class']]} №{test_objs[i]['instance']}")

    for idx, flips in [(0, [5, 20]), (4, [2, 10, 30])]:
        v = X_test[idx].copy()
        for pos in flips:
            v[pos] = 1.0 - v[pos]
        inference_demo(v, f"Искажённый тестовый пример (изменено клеток: {len(flips)})")

    inference_demo(alien_letter_vec, "«Чужая» буква П")
    inference_demo(alien_vecs[0], "Чужой почерк: пример 1 (З)")
    inference_demo(alien_vecs[1], "Чужой почерк: пример 2 (З)")

    print("\n" + "=" * 70)
    print("АУДИТ ГРАДИЕНТОВ (ЧИСЛЕННАЯ ПРОВЕРКА)")
    print("=" * 70)
    audit_gradients(base_net, X_train[0], y_train[0])

    print("\nВсе графики сохранены в PNG-файлы в текущей папке.")


def audit_gradients(net, x, target):
    eps = 1e-5

    def loss_fn():
        h, p = net.forward(x)
        return -math.log(max(p[target], 1e-12))

    z1 = net.W1 @ x + net.b1
    h = sigmoid(z1)
    z2 = net.W2 @ h + net.b2
    p = softmax(z2)
    t = np.zeros(3)
    t[target] = 1.0
    delta2 = p - t
    delta1 = (net.W2.T @ delta2) * h * (1.0 - h)
    grad_W2 = np.outer(delta2, h)
    grad_b2 = delta2.copy()
    grad_W1 = np.outer(delta1, x)
    grad_b1 = delta1.copy()

    max_rel_err = 0.0
    checks = [
        ("W1", net.W1, grad_W1),
        ("b1", net.b1, grad_b1),
        ("W2", net.W2, grad_W2),
        ("b2", net.b2, grad_b2),
    ]
    for name, param, grad in checks:
        flat_p = param.ravel()
        flat_g = grad.ravel()
        indices = [0, len(flat_p) // 2, len(flat_p) - 1]
        for idx in indices:
            orig = flat_p[idx]
            flat_p[idx] = orig + eps
            l_plus = loss_fn()
            flat_p[idx] = orig - eps
            l_minus = loss_fn()
            flat_p[idx] = orig
            num_g = (l_plus - l_minus) / (2 * eps)
            ana_g = flat_g[idx]
            denom = max(1e-8, abs(num_g) + abs(ana_g))
            rel_err = abs(num_g - ana_g) / denom
            max_rel_err = max(max_rel_err, rel_err)
            print(f"  {name}[{idx}]: аналит={ana_g:+.6f}, числ={num_g:+.6f}, отн.погр={rel_err:.2e}")
    print(f"Максимальная относительная погрешность аудита градиентов: {max_rel_err:.2e}")
    if max_rel_err < 1e-4:
        print("Градиенты реализованы КОРРЕКТНО.")
    else:
        print("ВНИМАНИЕ: возможна ошибка в градиентах!")


if __name__ == "__main__":
    main()