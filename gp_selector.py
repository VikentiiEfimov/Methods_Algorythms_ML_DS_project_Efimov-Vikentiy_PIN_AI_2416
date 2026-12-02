import copy
import numpy as np
from sklearn.metrics import roc_auc_score


# --- 1. Узел дерева выражений ---
class Node:
    def __init__(self, value, left=None, right=None):
        self.value = value  # Имя операции ('add', 'sub', ...), индекс признака (int) или константа (float)
        self.left = left    # Левый потомок (Node)
        self.right = right  # Правый потомок (Node)

    def is_leaf(self):
        return self.left is None and self.right is None

    def size(self):
        """Количество узлов в поддереве."""
        if self.is_leaf():
            return 1
        left_size = self.left.size() if self.left else 0
        right_size = self.right.size() if self.right else 0
        return 1 + left_size + right_size

    def get_used_features(self):
        """Возвращает множество индексов признаков, используемых в дереве."""
        if self.is_leaf():
            if isinstance(self.value, int):
                return {self.value}
            return set()
        features = set()
        if self.left:
            features |= self.left.get_used_features()
        if self.right:
            features |= self.right.get_used_features()
        return features

    def to_formula(self, feature_names):
        """Преобразует дерево в читаемую математическую формулу."""
        if self.is_leaf():
            if isinstance(self.value, int):
                return feature_names[self.value]
            return f"{self.value:.3f}"

        op_symbols = {
            "add": "+",
            "sub": "-",
            "mul": "*",
            "div": "/",
        }
        if self.value in op_symbols:
            left_str = self.left.to_formula(feature_names)
            right_str = self.right.to_formula(feature_names)
            return f"({left_str} {op_symbols[self.value]} {right_str})"
        elif self.value == "abs":
            return f"|{self.left.to_formula(feature_names)}|"
        elif self.value == "sqrt":
            return f"sqrt(|{self.left.to_formula(feature_names)}|)"
        return str(self.value)


# --- 2. Класс Символьной Регрессии для отбора признаков ---
class SymbolicRegressionSelector:
    def __init__(
        self,
        population_size=120,
        generations=40,
        max_depth=4,
        tournament_size=5,
        crossover_prob=0.7,
        mutation_prob=0.25,
        parsimony_coeff=0.002,
        sample_size=20000,
        random_state=42,
    ):
        self.population_size = population_size
        self.generations = generations
        self.max_depth = max_depth
        self.tournament_size = tournament_size
        self.crossover_prob = crossover_prob
        self.mutation_prob = mutation_prob
        self.parsimony_coeff = parsimony_coeff  # Штраф за сложность формулы
        self.sample_size = sample_size
        self.random_state = random_state

        self.binary_ops = ["add", "sub", "mul", "div"]
        self.unary_ops = ["abs", "sqrt"]
        self.best_individual_ = None
        self.best_score_ = -np.inf
        self.history_ = []
        self.selected_indices_ = []
        self.selected_features_ = []

    def _protected_div(self, a, b):
        """Безопасное деление без ZeroDivisionError и NaN."""
        with np.errstate(divide="ignore", invalid="ignore"):
            res = np.where(np.abs(b) > 1e-6, a / b, 1.0)
        return np.clip(res, -1e6, 1e6)

    def _evaluate_node(self, node, X):
        """Векторизованное вычисление значения дерева на матрице X."""
        if node.is_leaf():
            if isinstance(node.value, int):
                return X[:, node.value]
            return np.full(X.shape[0], node.value, dtype=np.float64)

        if node.value in self.binary_ops:
            left_val = self._evaluate_node(node.left, X)
            right_val = self._evaluate_node(node.right, X)
            if node.value == "add":
                return np.clip(left_val + right_val, -1e6, 1e6)
            elif node.value == "sub":
                return np.clip(left_val - right_val, -1e6, 1e6)
            elif node.value == "mul":
                return np.clip(left_val * right_val, -1e6, 1e6)
            elif node.value == "div":
                return self._protected_div(left_val, right_val)

        elif node.value in self.unary_ops:
            left_val = self._evaluate_node(node.left, X)
            if node.value == "abs":
                return np.abs(left_val)
            elif node.value == "sqrt":
                return np.sqrt(np.abs(left_val))

    def _generate_random_tree(self, n_features, depth, rng):
        """Рекурсивная генерация случайного дерева выражений."""
        if depth >= self.max_depth or (depth > 1 and rng.random() < 0.35):
            # Создаём лист: 85% признак, 15% случайная константа
            if rng.random() < 0.85:
                return Node(int(rng.integers(0, n_features)))
            return Node(float(rng.uniform(-2.0, 2.0)))

        # Создаём узел-операцию
        if rng.random() < 0.8:
            op = rng.choice(self.binary_ops)
            left = self._generate_random_tree(n_features, depth + 1, rng)
            right = self._generate_random_tree(n_features, depth + 1, rng)
            return Node(op, left, right)
        else:
            op = rng.choice(self.unary_ops)
            left = self._generate_random_tree(n_features, depth + 1, rng)
            return Node(op, left)

    def _get_all_nodes(self, node, parent=None, is_left=True):
        """Собирает список всех узлов дерева в формате (узел, родитель, левый_ли_потомок)."""
        nodes = [(node, parent, is_left)]
        if node.left:
            nodes.extend(self._get_all_nodes(node.left, node, True))
        if node.right:
            nodes.extend(self._get_all_nodes(node.right, node, False))
        return nodes

    def _crossover(self, parent1, parent2, rng):
        """Скрещивание: обмен случайными поддеревьями между двумя родителями."""
        child = copy.deepcopy(parent1)
        donor = copy.deepcopy(parent2)

        child_nodes = self._get_all_nodes(child)
        donor_nodes = self._get_all_nodes(donor)

        if len(child_nodes) <= 1 or len(donor_nodes) <= 1:
            return child

        # Выбираем случайный узел в потомке (кроме корня) и случайное поддерево у донора
        _, target_parent, is_left = child_nodes[rng.integers(1, len(child_nodes))]
        donor_subtree, _, _ = donor_nodes[rng.integers(0, len(donor_nodes))]

        if is_left:
            target_parent.left = donor_subtree
        else:
            target_parent.right = donor_subtree

        return child

    def _mutate(self, individual, n_features, rng):
        """Мутация: замена случайного поддерева на новое случайное дерево."""
        mutant = copy.deepcopy(individual)
        nodes = self._get_all_nodes(mutant)

        if len(nodes) <= 1:
            return self._generate_random_tree(n_features, 0, rng)

        _, target_parent, is_left = nodes[rng.integers(1, len(nodes))]
        new_subtree = self._generate_random_tree(n_features, self.max_depth - 2, rng)

        if is_left:
            target_parent.left = new_subtree
        else:
            target_parent.right = new_subtree

        return mutant

    def _fitness(self, tree, X, y):
        """Оценка качества формулы: ROC-AUC минус штраф за длину дерева."""
        raw_pred = self._evaluate_node(tree, X)
        # Если формула выродилась в константу
        if np.std(raw_pred) < 1e-8 or np.isnan(raw_pred).any():
            return 0.0

        # Сигмоида для перевода в вероятности
        probs = 1.0 / (1.0 + np.exp(-np.clip(raw_pred, -30, 30)))
        auc = roc_auc_score(y, probs)
        # Если формула даёт обратную корреляцию (AUC < 0.5), инвертируем знак
        if auc < 0.5:
            auc = 1.0 - auc

        penalty = self.parsimony_coeff * tree.size()
        return auc - penalty

    def _tournament_select(self, population, fitnesses, rng):
        """Турнирный отбор лучшего индивида из случайной подгруппы."""
        indices = rng.choice(len(population), size=self.tournament_size, replace=False)
        best_idx = indices[np.argmax([fitnesses[i] for i in indices])]
        return population[best_idx]

    def fit(self, X, y, feature_names=None):
        rng = np.random.default_rng(self.random_state)
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.int32)
        n_samples, n_features = X_arr.shape

        if feature_names is None:
            feature_names = [f"x_{i}" for i in range(n_features)]
        self.feature_names_ = list(feature_names)

        # Стратифицированная подвыборка для ускорения эволюции на 500k строках
        if self.sample_size and n_samples > self.sample_size:
            pos_idx = np.where(y_arr == 1)[0]
            neg_idx = np.where(y_arr == 0)[0]
            pos_ratio = len(pos_idx) / n_samples

            n_pos = int(self.sample_size * pos_ratio)
            n_neg = self.sample_size - n_pos

            sub_idx = np.concatenate([
                rng.choice(pos_idx, size=n_pos, replace=False),
                rng.choice(neg_idx, size=n_neg, replace=False),
            ])
            rng.shuffle(sub_idx)
            X_sub, y_sub = X_arr[sub_idx], y_arr[sub_idx]
        else:
            X_sub, y_sub = X_arr, y_arr

        # Инициализация начальной популяции
        population = [
            self._generate_random_tree(n_features, 0, rng)
            for _ in range(self.population_size)
        ]

        print(f"Запуск эволюции GP: популяция={self.population_size}, поколений={self.generations}, выборка={len(X_sub)} строк...")

        for gen in range(1, self.generations + 1):
            fitnesses = [self._fitness(ind, X_sub, y_sub) for ind in population]

            # Фиксируем лучшего в поколении
            gen_best_idx = int(np.argmax(fitnesses))
            gen_best_score = fitnesses[gen_best_idx]
            gen_best_ind = population[gen_best_idx]

            if gen_best_score > self.best_score_:
                self.best_score_ = gen_best_score
                self.best_individual_ = copy.deepcopy(gen_best_ind)
            self.history_.append(self.best_score_)
            if gen % 5 == 0 or gen == 1 or gen == self.generations:
                formula_str = self.best_individual_.to_formula(self.feature_names_)
                print(f"Поколение {gen:02d}/{self.generations} | Fitness: {self.best_score_:.4f} | Признаков: {len(self.best_individual_.get_used_features())} | Формула: {formula_str}")

            # Формируем следующее поколение (Элитизм: сохраняем топ-2 лучших)
            elite_indices = np.argsort(fitnesses)[-2:]
            next_population = [copy.deepcopy(population[i]) for i in elite_indices]

            while len(next_population) < self.population_size:
                p1 = self._tournament_select(population, fitnesses, rng)
                if rng.random() < self.crossover_prob:
                    p2 = self._tournament_select(population, fitnesses, rng)
                    offspring = self._crossover(p1, p2, rng)
                else:
                    offspring = copy.deepcopy(p1)

                if rng.random() < self.mutation_prob:
                    offspring = self._mutate(offspring, n_features, rng)

                # Ограничиваем максимальный размер дерева против раздувания (bloat)
                if offspring.size() <= 25:
                    next_population.append(offspring)

            population = next_population

        # Извлекаем отобранные признаки из лучшей формулы
        self.selected_indices_ = sorted(list(self.best_individual_.get_used_features()))
        self.selected_features_ = [self.feature_names_[i] for i in self.selected_indices_]
        return self

    def transform(self, X):
        """Возвращает матрицу только с отобранными признаками."""
        X_arr = np.asarray(X, dtype=np.float64)
        return X_arr[:, self.selected_indices_]

    def predict_formula_score(self, X):
        """Вычисляет сырой скор по выведенной формуле (можно использовать как новый признак)."""
        X_arr = np.asarray(X, dtype=np.float64)
        return self._evaluate_node(self.best_individual_, X_arr)
