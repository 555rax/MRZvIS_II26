import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FAM = "Хомиченко"
CLS = ["Х", "О", "М"]

VAR = 7
HID = 5
LR = 0.05
MMAX = 6

ETHR = 0.05
EMAX = 5000
TAU = 0.6

NR, NC = 7, 5
NIN = NR * NC
NOUT = 3

SEED0 = 1


def load_data(path, strict=False):
    with open(path, encoding="utf-8") as f:
        rows = [line.strip() for line in f if line.strip()]

    data = []
    k = 0

    while k < len(rows):
        tok = rows[k].split()

        if len(tok) != 4 or tok[0].lower() != "class" or tok[2].lower() != "sample":
            raise ValueError(f"Неверный заголовок: {rows[k]}")

        lab = int(tok[1])
        num = int(tok[3])

        if lab not in (1, 2, 3):
            raise ValueError(f"Недопустимый класс: {lab}")

        block = rows[k + 1:k + 1 + NR]

        if len(block) != NR:
            raise ValueError(f"Недостаточно строк для класса {lab}, пример {num}")

        for r in block:
            if len(r) != NC or not set(r) <= set("#."):
                raise ValueError(f"Ошибка сетки: класс {lab}, пример {num}")

        vector = np.array([
            1.0 if c == "#" else 0.0
            for r in block for c in r
        ])

        data.append((lab - 1, num, vector))
        k += NR + 1

    if strict:
        if len(data) != 30:
            raise ValueError(f"Ожидалось 30 объектов, найдено {len(data)}")

        for cl in range(3):
            nums = sorted(d[1] for d in data if d[0] == cl)
            if nums != list(range(1, 11)):
                raise ValueError(f"Для класса {CLS[cl]} нужны примеры 1–10")

    return data


def hot(i, n=NOUT):
    v = np.zeros(n)
    v[i] = 1.0
    return v


def split_ds(data):
    train = [d for d in data if d[1] <= 7]
    test = [d for d in data if d[1] >= 8]

    def convert(items):
        X = np.array([d[2] for d in items])
        Y = np.array([hot(d[0]) for d in items])
        labels = np.array([d[0] for d in items])
        nums = [d[1] for d in items]
        return X, Y, labels, nums

    return convert(train), convert(test)


def init(H, rng):
    return {
        "W": rng.uniform(-0.5, 0.5, (H, NIN)),
        "b": rng.uniform(-0.5, 0.5, H),
        "V": rng.uniform(-0.5, 0.5, (NOUT, H)),
        "c": rng.uniform(-0.5, 0.5, NOUT)
    }


def npar(H):
    return H * NIN + H + NOUT * H + NOUT


def sig(z):
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z))


def sm(z):
    z = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def fwd(P, x):
    h = sig(x @ P["W"].T + P["b"])
    p = sm(h @ P["V"].T + P["c"])
    return h, p


def ce(p, y):
    return -np.sum(y * np.log(p + 1e-12), axis=-1)


def bwd(P, x, y):
    h, p = fwd(P, x)
    d = p - y
    dh = (P["V"].T @ d) * h * (1 - h)

    return {
        "V": np.outer(d, h),
        "c": d,
        "W": np.outer(dh, x),
        "b": dh
    }


def es_ce(P, X, Y):
    _, p = fwd(P, X)
    return float(np.mean(ce(p, Y)))


def es_mse(P, X, Y):
    _, p = fwd(P, X)
    return float(np.mean(0.5 * np.sum((Y - p) ** 2, axis=1)))


def fit(X, Y, H, eta=LR, seed=0, ethr=ETHR, emax=EMAX):
    rng = np.random.default_rng(seed)
    P = init(H, rng)

    history_ce = [es_ce(P, X, Y)]
    history_mse = [es_mse(P, X, Y)]
    ep = 0

    while ep < emax and history_ce[-1] > ethr:
        for i in rng.permutation(len(X)):
            g = bwd(P, X[i], Y[i])

            for key in P:
                P[key] -= eta * g[key]

        ep += 1
        history_ce.append(es_ce(P, X, Y))
        history_mse.append(es_mse(P, X, Y))

    return P, ep, history_ce, history_mse, history_ce[-1] <= ethr


def pred(P, X):
    _, p = fwd(P, X)
    return np.argmax(p, axis=1), np.max(p, axis=1), p


def acc(t, p):
    return float(np.mean(np.asarray(t) == np.asarray(p)))


def cm(t, p, n=NOUT):
    M = np.zeros((n, n), dtype=int)

    for a, b in zip(t, p):
        M[a, b] += 1

    return M


def flip(x, m, rng):
    z = x.copy()
    idx = rng.choice(NIN, size=m, replace=False)
    z[idx] = 1 - z[idx]
    return z


def noise(P, X, t, mmax=MMAX, rep=50, seed=123):
    rng = np.random.default_rng(seed)
    all_acc = []
    class_acc = []

    for m in range(mmax + 1):
        correct = np.zeros(len(X))

        for i, x in enumerate(X):
            variants = np.array([
                flip(x, m, rng) for _ in range(rep)
            ])
            pr, _, _ = pred(P, variants)
            correct[i] = np.mean(pr == t[i])

        all_acc.append(float(correct.mean()))
        class_acc.append([
            float(correct[t == k].mean()) for k in range(NOUT)
        ])

    return np.array(all_acc), np.array(class_acc)


def grad_check(P, x, y, eps=1e-5):
    ga = bwd(P, x, y)
    worst = 0.0

    for key in P:
        flat = P[key].reshape(-1)
        gn = np.zeros_like(flat)

        for i in range(flat.size):
            old = flat[i]

            flat[i] = old + eps
            lp = ce(fwd(P, x)[1], y)

            flat[i] = old - eps
            lm = ce(fwd(P, x)[1], y)

            flat[i] = old
            gn[i] = (lp - lm) / (2 * eps)

        gk = ga[key].reshape(-1)
        rel = np.max(
            np.abs(gk - gn) /
            (np.abs(gk) + np.abs(gn) + 1e-12)
        )

        worst = max(worst, rel)

    return worst


def judge(P, x, tau=TAU):
    _, p = fwd(P, x)
    k = int(np.argmax(p))
    confidence = float(p[k])
    result = CLS[k] if confidence >= tau else "не распознано"

    return p, k, confidence, result


def mat_str(v):
    matrix = v.reshape(NR, NC)

    return "\n".join(
        "".join("#" if x > 0.5 else "." for x in row)
        for row in matrix
    )


def parse_mat(lines):
    if len(lines) != NR:
        raise ValueError("Нужно ввести 7 строк.")

    for row in lines:
        if len(row) != NC or not set(row) <= set("#."):
            raise ValueError("Каждая строка должна содержать 5 символов # и .")

    return np.array([
        1.0 if c == "#" else 0.0
        for row in lines for c in row
    ])


def run(P, x, title=""):
    p, k, confidence, result = judge(P, x)

    print(f"\n--- {title}")
    print(mat_str(x))
    print(" ".join(
        f"p({CLS[i]})={p[i]:.4f}" for i in range(NOUT)
    ))
    print(
        f"Класс: {CLS[k]}; уверенность: {confidence:.4f}; "
        f"решение (τ={TAU}): {result}"
    )


def rej(P, X, t, name):
    pr, confidence, _ = pred(P, X)
    rejected = confidence < TAU

    correct_rejected = (
        int(np.sum(rejected & (pr == t)))
        if t is not None else 0
    )

    print(
        f"{name}: всего {len(X)}, отвергнуто {int(rejected.sum())}, "
        f"среди отвергнутых правильных ответов: {correct_rejected}"
    )


def qc(data):
    X = np.array([d[2] for d in data])
    y = np.array([d[0] for d in data])

    nf = int(X.sum())

    within = {i: [] for i in range(NOUT)}
    between = []

    for i in range(len(X)):
        for j in range(i + 1, len(X)):
            d = int(np.sum(X[i] != X[j]))

            if y[i] == y[j]:
                within[y[i]].append(d)
            else:
                between.append(
                    (min(y[i], y[j]), max(y[i], y[j]), d)
                )

    within_mean = {
        i: float(np.mean(v)) for i, v in within.items()
    }

    between_mean = {}

    for a in range(NOUT):
        for b in range(a + 1, NOUT):
            values = [
                d for p, q, d in between if (p, q) == (a, b)
            ]
            between_mean[(a, b)] = float(np.mean(values))

    all_within = float(np.mean([
        d for values in within.values() for d in values
    ]))

    all_between = float(np.mean([
        d for _, _, d in between
    ]))

    return nf, within_mean, all_within, between_mean, all_between


def hdr(s, nf):
    return f"{s}\n{FAM}, вариант {VAR}, Nfill={nf}"


def plots(nf, cv, ep_h, M, na, nc, P, Xte, cf, tt, ti):
    plt.figure(figsize=(8, 5))

    for H, (history_ce, history_mse) in cv.items():
        plt.plot(history_mse, label=f"Es, H={H}")
        plt.plot(
            history_ce,
            "--",
            label=f"CE, H={H}"
        )

    plt.yscale("log")
    plt.xlabel("Эпоха")
    plt.ylabel("Ошибка")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.title(hdr("Сходимость", nf))
    plt.tight_layout()
    plt.savefig("fig_convergence.png", dpi=150)
    plt.close()

    plt.figure(figsize=(6, 4.5))

    for H, epochs in ep_h.items():
        plt.scatter([H] * len(epochs), epochs, label=f"H={H}")

    plt.xlabel("Количество скрытых нейронов H")
    plt.ylabel("Число эпох")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.title(hdr("Эпохи по пяти запускам", nf))
    plt.tight_layout()
    plt.savefig("fig_epochs.png", dpi=150)
    plt.close()

    plt.figure(figsize=(4.5, 4.2))
    plt.imshow(M, cmap="Blues")

    for i in range(NOUT):
        for j in range(NOUT):
            plt.text(j, i, M[i, j], ha="center", va="center")

    plt.xticks(range(NOUT), CLS)
    plt.yticks(range(NOUT), CLS)
    plt.xlabel("Предсказано")
    plt.ylabel("Истина")
    plt.title(hdr("Матрица ошибок", nf))
    plt.tight_layout()
    plt.savefig("fig_confusion.png", dpi=150)
    plt.close()

    plt.figure(figsize=(7, 4.5))
    ms = np.arange(len(na))

    plt.plot(ms, 100 * na, "o-", label="Общая")

    for k in range(NOUT):
        plt.plot(
            ms,
            100 * nc[:, k],
            "--s",
            label=f"Буква {CLS[k]}"
        )

    plt.axhline(80, linestyle=":")
    plt.xlabel("Число инвертированных клеток m")
    plt.ylabel("Accuracy, %")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.title(hdr("Устойчивость к шуму", nf))
    plt.tight_layout()
    plt.savefig("fig_noise.png", dpi=150)
    plt.close()

    H = P["W"].shape[0]
    fig, axs = plt.subplots(1, H, figsize=(2.6 * H, 3.6))
    vmax = np.max(np.abs(P["W"]))

    for j in range(H):
        ax = axs[j] if H > 1 else axs
        im = ax.imshow(
            P["W"][j].reshape(NR, NC),
            cmap="RdBu_r",
            vmin=-vmax,
            vmax=vmax
        )
        ax.set_title(f"Нейрон {j + 1}")
        ax.set_xticks(range(NC))
        ax.set_yticks(range(NR))

    fig.colorbar(im, ax=axs, shrink=0.8)
    fig.suptitle(hdr("Карты весов", nf))
    plt.savefig(
        "fig_weights.png",
        dpi=150,
        bbox_inches="tight"
    )
    plt.close()

    order = np.argsort(cf)[:3]
    _, probabilities = fwd(P, Xte)

    fig, axs = plt.subplots(1, 3, figsize=(10, 4.4))

    for ax, i in zip(axs, order):
        ax.imshow(Xte[i].reshape(NR, NC), cmap="Greys")
        ax.set_title(
            f"{CLS[tt[i]]} №{ti[i]}\n" +
            " ".join(
                f"{CLS[k]}={probabilities[i, k]:.3f}"
                for k in range(NOUT)
            ),
            fontsize=9
        )
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(hdr("Три неуверенных примера", nf))
    plt.savefig(
        "fig_uncertain.png",
        dpi=150,
        bbox_inches="tight"
    )
    plt.close()

    return order


def neurons(P):
    for j in range(P["W"].shape[0]):
        w = P["W"][j]
        top = np.argsort(-np.abs(w))[:4]

        cells = ", ".join(
            f"({t // NC + 1},{t % NC + 1}):{w[t]:+.2f}"
            for t in top
        )

        v = P["V"][:, j]
        a = CLS[int(np.argmax(v))]
        b = CLS[int(np.argmin(v))]

        print(
            f"Нейрон {j + 1}: "
            f"v={np.round(v, 2)}; "
            f"усиливает {a}, подавляет {b}; "
            f"важные клетки: {cells}"
        )


def main():
    data = load_data("dataset.txt", strict=True)

    print("Контроль качества датасета")

    nf, wm, wa, bm, ba = qc(data)

    print("Nfill =", nf)

    for k in range(NOUT):
        print(
            f"Внутри класса {CLS[k]}: "
            f"среднее расстояние Хэмминга = {wm[k]:.2f}"
        )

    print("Среднее расстояние внутри классов:", round(wa, 2))

    for (a, b), value in bm.items():
        print(
            f"Между классами {CLS[a]} и {CLS[b]}: "
            f"{value:.2f}"
        )

    print("Среднее расстояние между классами:", round(ba, 2))

    (Xtr, Ytr, ctr, itr), (Xte, Yte, cte, ite) = split_ds(data)

    print("\nПроверка градиентов")

    Pc = init(HID, np.random.default_rng(0))

    print(
        "Максимальное относительное отклонение:",
        f"{grad_check(Pc, Xtr[0], Ytr[0]):.2e}"
    )

    print("\nБазовый эксперимент")

    P, ep, history_ce, history_mse, ok = fit(
        Xtr, Ytr, HID, LR, SEED0
    )

    prtr, _, _ = pred(P, Xtr)
    prte, cf, _ = pred(P, Xte)

    Mtr = cm(ctr, prtr)
    Mte = cm(cte, prte)

    print("H =", HID)
    print("η =", LR)
    print("Эпохи =", ep)
    print("Критерий достигнут:", ok)
    print("Итоговая CE =", round(history_ce[-1], 4))
    print("Accuracy train =", round(acc(ctr, prtr), 4))
    print("Accuracy test =", round(acc(cte, prte), 4))
    print("Матрица ошибок train:\n", Mtr)
    print("Матрица ошибок test:\n", Mte)

    correct = prte == cte
    incorrect = ~correct

    if correct.any():
        print(
            "Средняя уверенность на верных тестах:",
            round(float(cf[correct].mean()), 4)
        )

    if incorrect.any():
        print(
            "Средняя уверенность на ошибочных тестах:",
            round(float(cf[incorrect].mean()), 4)
        )

    print("\nИсследование количества скрытых нейронов")

    cv = {}
    ep_h = {}

    for H in (2, HID, 2 * HID):
        epochs = []
        accuracies = []
        failed = 0

        for s in range(5):
            Ph, e, hist_ce, hist_mse, reached = fit(
                Xtr, Ytr, H, LR, seed=100 + s
            )

            epochs.append(e)
            accuracies.append(acc(cte, pred(Ph, Xte)[0]))
            failed += int(not reached)

            if s == 0:
                cv[H] = (hist_ce, hist_mse)

        ep_h[H] = epochs

        print(
            f"H={H}; параметров={npar(H)}; "
            f"эпохи={np.mean(epochs):.1f} "
            f"({min(epochs)}–{max(epochs)}); "
            f"accuracy={np.mean(accuracies):.3f}; "
            f"не достигли критерия={failed}"
        )

    print("\nШумовой тест")

    na, nc = noise(P, Xte, cte)

    for m in range(len(na)):
        print(
            f"m={m}: общая={100 * na[m]:.1f}% "
            + " ".join(
                f"{CLS[k]}={100 * nc[m, k]:.1f}%"
                for k in range(NOUT)
            )
        )

    below = [
        m for m in range(len(na))
        if na[m] < 0.8
    ]

    print(
        "Первое m с accuracy ниже 80%:",
        below[0] if below else "не достигнуто"
    )

    print("\nКарты весов")
    neurons(P)

    order = plots(
        nf, cv, ep_h, Mte, na, nc,
        P, Xte, cf, cte, ite
    )

    _, probabilities = fwd(P, Xte)

    print("\nТри самых неуверенных примера")

    for i in order:
        print(
            f"{CLS[cte[i]]} №{ite[i]}: "
            + " ".join(
                f"{CLS[k]}={probabilities[i, k]:.4f}"
                for k in range(NOUT)
            )
        )
        print(mat_str(Xte[i]))

    print("\nПроверка порога отказа")
    rej(P, Xte, cte, "Тестовая выборка")

    try:
        foreign = load_data("foreign.txt")
        Xf = np.array([d[2] for d in foreign])
        cf_ = np.array([d[0] for d in foreign])
        prf = pred(P, Xf)[0]

        print("Accuracy на чужом почерке:", acc(cf_, prf))
        print("Матрица ошибок:\n", cm(cf_, prf))
        rej(P, Xf, cf_, "Чужой почерк")

        for d in foreign:
            run(
                P,
                d[2],
                f"Чужой почерк: {CLS[d[0]]} №{d[1]}"
            )

    except FileNotFoundError:
        print("foreign.txt не найден")

    try:
        alien = load_data("alien.txt")
        Xa = np.array([d[2] for d in alien])

        for i, x in enumerate(Xa):
            run(P, x, "Чужая буква")

        rej(P, Xa, None, "Чужая буква")

    except FileNotFoundError:
        print("alien.txt не найден")

    print("\nРежим функционирования")

    for i in range(min(3, len(Xtr))):
        run(
            P,
            Xtr[i],
            f"Обучающий пример: {CLS[ctr[i]]} №{itr[i]}"
        )

    for i in range(min(3, len(Xte))):
        run(
            P,
            Xte[i],
            f"Тестовый пример: {CLS[cte[i]]} №{ite[i]}"
        )

    rng = np.random.default_rng(7)

    for m, i in (
        (3, 0),
        (6, min(4, len(Xte) - 1))
    ):
        run(
            P,
            flip(Xte[i], m, rng),
            f"Искажённый пример: {CLS[cte[i]]} №{ite[i]}, m={m}"
        )

    if "--interactive" in sys.argv:
        print("Введите 7 строк по 5 символов (#/.). Пустая строка — выход.")

        while True:
            lines = []

            for _ in range(NR):
                s = input().strip()

                if not s:
                    break

                lines.append(s)

            if not lines:
                break

            try:
                run(P, parse_mat(lines), "Введённая сетка")
            except ValueError as e:
                print("Ошибка:", e)


if __name__ == "__main__":
    main()
