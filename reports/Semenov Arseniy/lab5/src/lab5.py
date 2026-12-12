"""ЛР 5, вариант 1: классификация букв С, Е, М.

Запуск: python lab5.py
Зависимости: numpy, matplotlib.
По умолчанию используются встроенные электронные сетки 7×5.
Опции --dataset, --cross и --foreign читают внешние текстовые сетки.
Формат файлов можно увидеть в lab5_results после первого запуска.
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

LETTERS = 'СЕМ'
SEEDS = (42, 43, 44, 45, 46)
WIDTHS = (2, 3, 6)
LR, EE, LIMIT, TAU, MMAX, REPEATS = .1, .05, 5000, .6, 6, 50

# Каждый элемент — 7 строк одной сетки. Первые 7 сеток класса обучающие.
GRIDS = (
    (
        '.###./#...#/#..../#..../#..../#...#/.###.',
        '..###/.#.../#..../#..../#..../.#.../..###',
        '.####/##.../#..../#..../#..../##.../.####',
        '...##/..#../.#.../.#.../.#.../..#../...##',
        '.###./##..#/#..../#..../#..../##.../.####',
        '..##./.#..#/.#.../#..../#..../.#.../..###',
        '####./#...#/#..../#..../#..../#...#/####.',
        '.###./#...#/#..../#..../.#.../..#.#/...##',
        '..###/.#.../##.../##.../##.../.#.../..###',
        '.####/.#.../#..../#..../.#.../.#.../..###',
    ),
    (
        '#####/#..../#..../####./#..../#..../#####',
        '.####/.#.../.#.../.###./.#.../.#.../.####',
        '####./##.../#..../###../#..../##.../#####',
        '#####/#..../#..../###../#..../#..../####.',
        '.####/##.../##.../####./##.../##.../#####',
        '..###/..#../..#../..##./..#../.#.../.####',
        '####./#..../#..../.###./.#.../.#.../.####',
        '.####/.#.../.#.../.####/.#.../.#.../.###.',
        '####./#..../#..../###../#..../##.../.####',
        '#####/##.../#..../####./#..../#..../####.',
    ),
    (
        '#...#/##.##/#.#.#/#...#/#...#/#...#/#...#',
        '#...#/##.##/##.##/#.#.#/#...#/#...#/#...#',
        '#...#/##..#/#.#.#/#..##/#...#/#...#/#...#',
        '.#..#/.##.#/.#.##/.#..#/.#..#/.#..#/.#..#',
        '#...#/##.##/#####/##.##/##.##/#...#/#...#',
        '#...#/#...#/##.##/#.#.#/#...#/#...#/.#..#',
        '#...#/##.##/#.#.#/#.#.#/#...#/#...#/#...#',
        '#...#/##.##/##.##/#...#/#...#/#...#/.#..#',
        '.#..#/.##.#/.#.##/.#..#/.#..#/#...#/#...#',
        '#...#/##.##/#.#.#/#...#/#...#/#..##/#...#',
    ),
)
CROSS_GRIDS = (
    ('..###/..#../.#.../.#.../.#.../..#../..###',
     '#####/##.../##.../##.../##.../##.../#####'),
    ('..###/..#../..#../..###/..#../..#../..###',
     '#####/#..../#..../#..../###../#..../#####'),
    ('#...#/#...#/##.##/##.##/#.#.#/#...#/#...#',
     '.#..#/.#..#/.##.#/.#.##/.#..#/.#..#/.#..#'),
)
FOREIGN_GRID = '.###./#...#/#...#/#...#/#...#/#...#/.###.'  # О


def encode(lines):
    if len(lines) != 7 or any(len(row) != 5 or set(row)-{'#','.'} for row in lines):
        raise ValueError('Нужно 7 строк по 5 символов # или .')
    return np.array([cell == '#' for row in lines for cell in row], dtype=float)


def decode(x):
    return [''.join('#' if u else '.' for u in row) for row in x.reshape(7, 5)]


def serialize(classes):
    blocks = []
    for label, grids in enumerate(classes, 1):
        for number, grid in enumerate(grids, 1):
            blocks.append(f'{label} {number}\n' + grid.replace('/', '\n'))
    return '\n\n'.join(blocks) + '\n'


def read_dataset(path, per_class):
    lines = [line.strip() for line in path.read_text(encoding='utf-8-sig').splitlines()
             if line.strip()]
    if len(lines) % 8:
        raise ValueError(f'{path.name}: каждый объект занимает 8 строк.')
    rows = {}
    for i in range(0, len(lines), 8):
        key = tuple(map(int, lines[i].split()))
        if key in rows:
            raise ValueError(f'{path.name}: повтор заголовка {key}.')
        rows[key] = encode(lines[i+1:i+8])
    expected = list(itertools.product(range(1, 4), range(1, per_class+1)))
    if set(expected) != set(rows):
        raise ValueError(f'{path.name}: нужны все номера классов 1–3 и образцов 1–{per_class}.')
    return (np.stack([rows[key] for key in expected]),
            np.array([key[0]-1 for key in expected]),
            np.array([key[1] for key in expected]))


def quality(x, y):
    within = {letter: [] for letter in LETTERS}
    between = {LETTERS[i]+LETTERS[j]: [] for i,j in itertools.combinations(range(3), 2)}
    for i, j in itertools.combinations(range(len(x)), 2):
        a, b = y[i], y[j]
        distance = int(np.count_nonzero(x[i] != x[j]))
        if a == b:
            within[LETTERS[a]].append(distance)
        else:
            between[LETTERS[min(a,b)]+LETTERS[max(a,b)]].append(distance)
    if len(np.unique(x, axis=0)) != len(x):
        raise ValueError('Обнаружены совпадающие сетки в основном датасете.')
    return {'nfill': int(x.sum()),
            'within': {key: float(np.mean(value)) for key,value in within.items()},
            'between': {key: float(np.mean(value)) for key,value in between.items()},
            'within_mean': float(np.mean(sum(within.values(), []))),
            'between_mean': float(np.mean(sum(between.values(), [])))}


def sigmoid(x):
    e = np.exp(-np.abs(x))
    return np.where(x >= 0., 1./(1.+e), e/(1.+e))


def softmax(z):
    shifted = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(shifted)
    return e / e.sum(axis=-1, keepdims=True)


def one_hot(y):
    result = np.zeros((len(y), 3))
    result[np.arange(len(y)), y] = 1.
    return result


def cross_entropy(logits, targets):
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    return float(np.mean(np.log(np.exp(shifted).sum(axis=-1))
                         - np.sum(targets*shifted, axis=-1)))


class MLP:
    def __init__(self, hidden, seed):
        rng = np.random.default_rng(seed)
        self.w = rng.uniform(-.3, .3, (hidden, 35))
        self.b = np.zeros(hidden)
        self.v = rng.uniform(-.3, .3, (3, hidden))
        self.c = np.zeros(3)

    def parameters(self):
        return self.w, self.b, self.v, self.c

    def forward(self, x):
        h = sigmoid(x @ self.w.T + self.b)
        logits = h @ self.v.T + self.c
        return h, logits, softmax(logits)

    def gradients(self, x, target):
        h, _, prob = self.forward(x)
        output_delta = prob-target
        hidden_delta = (self.v.T @ output_delta)*h*(1.-h)
        return (np.outer(hidden_delta, x), hidden_delta,
                np.outer(output_delta, h), output_delta)

    def step(self, x, target):
        gradients = self.gradients(x, target)
        for parameter, gradient in zip(self.parameters(), gradients):
            parameter -= LR*gradient


def train(x, y, tx, ty, hidden, seed):
    model = MLP(hidden, seed)
    rng = np.random.default_rng(seed + 50000)
    y, ty = one_hot(y), one_hot(ty)
    es, test_ce = [], []
    for epoch in range(LIMIT+1):
        es.append(cross_entropy(model.forward(x)[1], y))
        test_ce.append(cross_entropy(model.forward(tx)[1], ty))
        if es[-1] <= EE or epoch == LIMIT:
            break
        for i in rng.permutation(len(x)):
            model.step(x[i], y[i])
    return model, es, test_ce


def confusion(y, predicted):
    result = np.zeros((3,3), dtype=int)
    np.add.at(result, (y, predicted), 1)
    return result


def evaluate(model, x, y):
    prob = model.forward(x)[2]
    predicted = np.argmax(prob, axis=1)
    confidence = prob.max(axis=1)
    correct = predicted == y
    reject = confidence < TAU
    return {'accuracy': float(np.mean(correct)), 'confusion': confusion(y,predicted).tolist(),
            'prob': prob.tolist(), 'predicted': predicted.tolist(),
            'confidence': confidence.tolist(),
            'mean_correct': float(np.mean(confidence[correct])) if correct.any() else None,
            'mean_wrong': float(np.mean(confidence[~correct])) if (~correct).any() else None,
            'reject': int(reject.sum()), 'rejected_correct': int(np.sum(reject & correct))}


def flip(x, cells):
    result = x.copy()
    result[cells] = 1.-result[cells]
    return result


def noise_test(model, x, y):
    rng = np.random.default_rng(5150)
    rows = []
    for m in range(MMAX+1):
        noisy = np.stack([flip(row,rng.choice(35,m,replace=False))
                          for row in x for _ in range(REPEATS)])
        targets = np.repeat(y, REPEATS)
        correct = model.forward(noisy)[2].argmax(axis=1) == targets
        rows.append([float(correct.mean()),
                     *[float(correct[targets==c].mean()) for c in range(3)]])
    return rows


def numerical_gradient(model, x, y, eps=1e-5):
    result = []
    for parameter in model.parameters():
        gradient = np.zeros_like(parameter)
        for idx in np.ndindex(parameter.shape):
            old = parameter[idx]
            parameter[idx] = old+eps
            plus = cross_entropy(model.forward(x)[1], y)
            parameter[idx] = old-eps
            minus = cross_entropy(model.forward(x)[1], y)
            parameter[idx] = old
            gradient[idx] = (plus-minus)/(2.*eps)
        result.append(gradient)
    return result


def gradient_audit(model, x, target):
    analytical = model.gradients(x, target)
    numerical = numerical_gradient(model, x, target)
    return max(float(np.max(np.abs(a-b))) for a,b in zip(analytical,numerical))


def manual_step():
    # Методичка не фиксирует веса. Контрольная сеть 35–3–3, V=1.
    # Вход 1 только в клетке (1,1); веса только в её столбце.
    model = MLP(3, 0)
    model.w.fill(0.)
    model.w[:,0] = [.1, -.2, .3]
    model.v[:] = [[.2,-.1,.1],[-.2,.3,.1],[.1,.2,-.3]]
    x = np.zeros(35)
    x[0] = 1.
    target = np.array([1.,0.,0.])
    h, logits, prob = model.forward(x)
    dw, db, dv, dc = model.gradients(x,target)
    before = cross_entropy(logits,target)
    model.step(x,target)
    return {'h': h.tolist(), 'logits': logits.tolist(), 'prob': prob.tolist(),
            'loss': before, 'dw': dw[:,0].tolist(), 'db': db.tolist(),
            'dv': dv.tolist(), 'dc': dc.tolist(), 'w_new': model.w[:,0].tolist(),
            'b_new': model.b.tolist(), 'v_new': model.v.tolist(), 'c_new': model.c.tolist(),
            'loss_new': cross_entropy(model.forward(x)[1],target)}


def weight_notes(model, x, y):
    means = np.stack([model.forward(x[y==c])[0].mean(axis=0) for c in range(3)])
    result = []
    for j,w in enumerate(model.w):
        centered = model.v[:,j]-model.v[:,j].mean()
        top = np.argsort(-np.abs(w),kind='stable')[:3]
        result.append({'v': model.v[:,j].tolist(), 'centered': centered.tolist(),
                       'favored': LETTERS[int(np.argmax(centered))],
                       'class_mean_h': means[:,j].tolist(),
                       'cells': [[int(i//5+1),int(i%5+1),float(w[i])] for i in top]})
    return result


def classify(model, x):
    probs = model.forward(x)[2]
    index = int(np.argmax(probs))
    confidence = float(probs[index])
    return {'grid': decode(x), 'probs': probs.tolist(), 'candidate': LETTERS[index],
            'confidence': confidence,
            'decision': LETTERS[index] if confidence>=TAU else 'не распознано'}


def print_prediction(result):
    print('\n'.join(result['grid']))
    print('  '.join(f'{letter}={prob:.4f}' for letter,prob in zip(LETTERS,result['probs'])))
    print(f'Кандидат {result["candidate"]}, уверенность {result["confidence"]:.4f}. '
          f'Решение: {result["decision"]}.')


def interactive(model):
    print('Введите 7 строк по 5 символов # и . или q для выхода.')
    while True:
        lines = []
        try:
            for i in range(7):
                row = input(f'{i+1}> ').strip()
                if row.lower() in {'q','exit','выход'}:
                    return
                if len(row)!=5 or set(row)-{'#','.'}:
                    raise ValueError('Ожидалась строка из 5 символов # и .')
                lines.append(row)
            print_prediction(classify(model,encode(lines)))
        except ValueError as exc:
            print(f'{exc} Начните ввод сетки заново.')
        except (EOFError,KeyboardInterrupt):
            print()
            return


def plots(data, main_x, main_y, numbers, cross_x, cross_y, cx_numbers, model, out, show):
    import matplotlib
    if not show:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    suffix = f'Семёнов · вариант 1 · Nfill = {data["quality"]["nfill"]}'
    def save(fig, title, filename):
        fig.suptitle(f'{title}\n{suffix}', fontsize=12)
        fig.savefig(out/filename, dpi=175, bbox_inches='tight')
    def grid(ax, x):
        ax.imshow(x.reshape(7,5), cmap='Greys', vmin=0, vmax=1)
        ax.set_xticks(np.arange(-.5,5,1), minor=True)
        ax.set_yticks(np.arange(-.5,7,1), minor=True)
        ax.grid(which='minor', color='#aaaaaa', linewidth=.5)
        ax.tick_params(which='both', length=0, labelbottom=False, labelleft=False)
    fig, axes = plt.subplots(3,10,figsize=(11,4.7),layout='constrained')
    for ax,x,y,i in zip(axes.flat,main_x,main_y,numbers):
        grid(ax,x)
        ax.set_title(f'{LETTERS[y]}{i}'+(' · тест' if i>=8 else ''),fontsize=8)
    save(fig,'Основной лист 7×5','dataset.png')
    fig, axes = plt.subplots(1,6,figsize=(8,2.4),layout='constrained')
    for ax,x,y,i in zip(axes,cross_x,cross_y,cx_numbers):
        grid(ax,x)
        ax.set_title(f'{LETTERS[y]}{i}')
    save(fig,'Кросс-набор другого начертания','cross.png')
    fig, ax = plt.subplots(figsize=(8,3.8),layout='constrained')
    for hidden,color in zip(WIDTHS,['#2466a4','#bc492b','#30875b']):
        row = next(r for r in data['runs'] if r['H']==hidden and r['seed']==SEEDS[0])
        ax.semilogy(row['es'],color=color,label=f'H={hidden}, Es = CE train')
        ax.semilogy(row['test_ce'],'--',color=color,label=f'H={hidden}, CE test')
    ax.axhline(EE,color='black',linestyle=':',label='Ee = 0,05')
    ax.set(xlabel='Эпоха',ylabel='Средняя кросс-энтропия')
    ax.legend(ncol=2,fontsize=8)
    ax.grid(alpha=.22)
    save(fig,'Сходимость при seed 42','convergence.png')
    fig, ax = plt.subplots(figsize=(8,3.8),layout='constrained')
    pos = np.arange(len(SEEDS))
    for offset,hidden in enumerate(WIDTHS):
        rows = [r for r in data['runs'] if r['H']==hidden]
        bars = ax.bar(pos+(offset-1)*.25,[r['epochs'] for r in rows],.24,label=f'H={hidden}')
        for bar,r in zip(bars,rows):
            if not r['converged']:
                bar.set_hatch('//')
        ax.bar_label(bars,fontsize=8,padding=2)
    ax.set_xticks(pos,SEEDS)
    ax.set(xlabel='Seed',ylabel='Эпохи')
    ax.margins(y=.23)
    ax.legend()
    save(fig,'Разброс длительности обучения','epochs.png')
    fig, axes = plt.subplots(1,3,figsize=(9,3.1),layout='constrained')
    for ax,key,title in zip(axes,['train','test','cross'],['Train','Test','Кросс']):
        matrix = np.array(data[key]['confusion'])
        ax.imshow(matrix,cmap='Blues',vmin=0,vmax=7)
        ax.set(xticks=range(3),yticks=range(3),xticklabels=list(LETTERS),yticklabels=list(LETTERS),
               xlabel='Прогноз',ylabel='Эталон',title=title)
        for i,j in itertools.product(range(3),repeat=2):
            ax.text(j,i,matrix[i,j],ha='center',va='center',
                    color='white' if matrix[i,j]>4 else 'black')
    save(fig,'Матрицы ошибок базовой сети','confusion.png')
    fig, ax = plt.subplots(figsize=(8,3.8),layout='constrained')
    for name,y in zip(['Общая',*LETTERS],np.array(data['noise']).T):
        ax.plot(range(MMAX+1),100*y,'o-',label=name)
    ax.axhline(80,color='black',linestyle=':',label='80%')
    ax.set(xlabel='Число инвертированных клеток m',ylabel='Accuracy, %',xticks=range(MMAX+1))
    ax.legend(ncol=3)
    ax.grid(alpha=.22)
    save(fig,'Устойчивость к инверсии клеток','noise.png')
    fig, axes = plt.subplots(1,3,figsize=(8,4),layout='constrained')
    limit = float(np.max(np.abs(model.w)))
    for j,ax in enumerate(axes):
        im = ax.imshow(model.w[j].reshape(7,5),cmap='RdBu_r',vmin=-limit,vmax=limit)
        ax.set(title=f'Нейрон {j+1}',xticks=range(5),yticks=range(7),
               xticklabels=range(1,6),yticklabels=range(1,8),xlabel='Столбец')
        ax.set_ylabel('Строка')
    fig.colorbar(im,ax=axes,shrink=.8,label='Вес')
    save(fig,'Карты входных весов','weights.png')
    fig, axes = plt.subplots(1,3,figsize=(8,3),layout='constrained')
    for ax,row in zip(axes,data['uncertain']):
        grid(ax,encode(row['grid']))
        probs = '  '.join(f'{letter}:{p:.3f}' for letter,p in zip(LETTERS,row['probs']))
        ax.set_title(f'{row["label"]} → {row["candidate"]}\n{probs}',fontsize=9)
    save(fig,'Три примера с наименьшей уверенностью','uncertain.png')
    if show:
        plt.show()
    plt.close('all')


def run(args):
    out = args.out
    out.mkdir(parents=True,exist_ok=True)
    def ensure(path, name, content):
        if path is not None:
            return path
        target = out/name
        target.write_text(content,encoding='utf-8')
        return target
    source = ensure(args.dataset,'dataset.txt',serialize(GRIDS))
    alternate = ensure(args.cross,'cross_dataset.txt',serialize(CROSS_GRIDS))
    foreign_path = ensure(args.foreign,'foreign.txt',FOREIGN_GRID.replace('/','\n')+'\n')
    x,y,number = read_dataset(source,10)
    cx,cy,cnumber = read_dataset(alternate,2)
    foreign = encode(foreign_path.read_text(encoding='utf-8-sig').splitlines())
    stats = quality(x,y)
    if min(stats['within'].values()) < 3.:
        raise ValueError('Среднее расстояние внутри одного из классов меньше 3.')
    tr,te = number<=7,number>=8
    runs = []
    model = None
    for hidden,seed in itertools.product(WIDTHS,SEEDS):
        fitted,es,ce = train(x[tr],y[tr],x[te],y[te],hidden,seed)
        runs.append({'H':hidden,'seed':seed,'epochs':len(es)-1,'es':es,'test_ce':ce,
                     'final_es':es[-1],'converged':es[-1]<=EE,
                     'test_accuracy':evaluate(fitted,x[te],y[te])['accuracy']})
        if hidden==3 and seed==SEEDS[0]:
            model = fitted
    test = evaluate(model,x[te],y[te])
    test_x,test_y,test_number = x[te],y[te],number[te]
    def item(label, row, truth=None, flips=None):
        return dict(classify(model,row),label=label,truth=truth,flips=flips)
    uncertain = [item(f'{LETTERS[test_y[i]]}{test_number[i]}',test_x[i],LETTERS[test_y[i]])
                 for i in np.argsort(test['confidence'],kind='stable')[:3]]
    demos = []
    for class_id,letter in enumerate(LETTERS):
        demos.append(item(f'Train {letter}1',x[class_id*10],letter))
        demos.append(item(f'Test {letter}8',x[class_id*10+7],letter))
    for i,cells in [(0,[0,1,6]),(7,[1,5,6,10,14,24])]:
        label = f'Шум {LETTERS[test_y[i]]}{test_number[i]}'
        demos.append(item(label,flip(test_x[i],cells),LETTERS[test_y[i]],len(cells)))
    foreign_result = item('Чужая О', foreign, 'О')
    demos.append(foreign_result)
    for i in (1,3):
        demos.append(item(f'Кросс {LETTERS[cy[i]]}{cnumber[i]}',cx[i],LETTERS[cy[i]]))
    noise = noise_test(model,test_x,test_y)
    audits = []
    for stage,net in [('до',MLP(3,SEEDS[0])),('после',model)]:
        for i in [0,10,20]:
            target = one_hot(y[i:i+1])[0]
            audits.append({'stage':stage,'class':LETTERS[y[i]],
                           'max_abs':gradient_audit(net,x[i],target)})
    data = {'quality':stats,'runs':runs,'train':evaluate(model,x[tr],y[tr]),
            'test':test,'cross':evaluate(model,cx,cy),'foreign':foreign_result,
            'uncertain':uncertain,'noise':noise,'weights':weight_notes(model,x[tr],y[tr]),
            'first_below':next((m for m,row in enumerate(noise) if row[0]<.8),None),
            'audit':audits,'manual':manual_step(),'demos':demos,
            'test_grids':[decode(row) for row in test_x],
            'cross_grids':[decode(row) for row in cx],
            'model':[p.tolist() for p in model.parameters()]}
    (out/'results.json').write_text(json.dumps(data,ensure_ascii=False,indent=2,
                                              allow_nan=False),encoding='utf-8')
    print('Контроль датасета:',stats)
    for row in runs:
        print(f'H={row["H"]}, seed={row["seed"]}, эпох={row["epochs"]}, '
              f'Es={row["final_es"]:.6f}, test={row["test_accuracy"]:.1%}')
    for key in ('train','test','cross'):
        print(key, f'accuracy={data[key]["accuracy"]:.1%}', data[key]['confusion'])
    print('Первое m с accuracy < 80%:',data['first_below'])
    print('Максимум ошибки градиента:',max(a['max_abs'] for a in audits))
    for row in demos:
        print('\n'+row['label'])
        print_prediction(row)
    plots(data,x,y,number,cx,cy,cnumber,model,out,not args.no_show)
    if not args.no_input:
        interactive(model)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path(__file__).resolve().parent/'lab5_results')
    parser.add_argument('--dataset',type=Path)
    parser.add_argument('--cross',type=Path)
    parser.add_argument('--foreign',type=Path)
    parser.add_argument('--no-show',action='store_true')
    parser.add_argument('--no-input',action='store_true')
    args = parser.parse_args()
    try:
        run(args)
    except (ValueError,OSError) as exc:
        parser.exit(2,f'Ошибка: {exc}\n')


if __name__ == '__main__':
    main()
