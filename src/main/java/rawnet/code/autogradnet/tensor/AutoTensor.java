package rawnet.code.autogradnet.tensor;

import java.util.*;
import java.util.function.Consumer;

/**
 * Тензор с поддержкой autograd: расширяет {@link Tensor} полем {@code grad},
 * историей вычислений и операциями, которые записывают {@code backwardFn}.
 *
 * <p><b>Граф вычислений.</b> Каждая операция создаёт {@code AutoTensor},
 * у которого:
 * <ul>
 *   <li>{@code inputs} — родители в графе (те, от кого зависим);</li>
 *   <li>{@code backwardFn} — {@code Consumer<AutoTensor>}, раздающий
 *       градиент входам (замыкание на parents и локальные значения);</li>
 *   <li>{@code requiresGrad} — OR по входам (или явно).</li>
 * </ul>
 *
 * <p><b>Backward.</b> {@link #backward()} — топологическая сортировка
 * (итеративная — без риска переполнения стека) + обратный обход:
 * {@code grad} узла уже накоплен, вызываем {@code backwardFn.accept(node)}.
 * Стартовое условие: {@code grad} этого тензора = 1 (или единицы, если
 * size > 1).
 *
 * <p><b>Broadcast.</b> Операции {@code add}/{@code mul}/... поддерживают
 * broadcasting. В backward градиент «сжимается» через
 * {@link Tensor#unbroadcast(int[])} обратно к форме входа.
 *
 * <p><b>Смешанные типы.</b> {@code add(Tensor other)} принимает любой
 * {@link Tensor}. Если {@code other} — не {@code AutoTensor}, он
 * оборачивается в {@code AutoTensor.of(other, false)} — константа,
 * градиент через неё не идёт.
 */
public class AutoTensor extends Tensor {

    // ==================== поля autograd ====================

    /**
     * Накопленный градиент (∂L/∂this). Ленивый — {@code null} до первого
     * {@link #backward()} (или если узел не участвует).
     *
     * <p>Форма совпадает с {@code shape} — всегда contiguous.
     */
    private Tensor grad;

    /** Родители в графе (от кого зависим). */
    private final AutoTensor[] inputs;

    /** Как раздать градиент входам. Вызывается с {@code self}. */
    private Consumer<AutoTensor> backwardFn;

    /** Нужно ли считать градиент по этому тензору. */
    private boolean requiresGrad;

    // ==================== конструкторы ====================

    /**
     * Лист графа: данные + форма + флаг {@code requiresGrad}.
     * Внутренний — используется в фабриках {@link #of}.
     */
    private AutoTensor(float[] data, int[] shape, boolean requiresGrad) {
        super(data, 0, shape, Tensor.canonicalStrides(shape));
        this.inputs = new AutoTensor[0];
        this.backwardFn = self -> {};
        this.requiresGrad = requiresGrad;
    }

    /** Внутренний: из готового буфера (для views — TODO позже). */
    private AutoTensor(float[] data, int offset, int[] shape, int[] strides,
                       AutoTensor[] inputs, boolean requiresGrad) {
        super(data, offset, shape, strides);
        this.inputs = inputs;
        this.backwardFn = self -> {};
        this.requiresGrad = requiresGrad;
    }

    /**
     * Внутренний конструктор для узлов-операций: данные + форма + родители
     * + флаг. Буфер — contiguous, offset = 0.
     */
    private AutoTensor(float[] data, int[] shape,
                       AutoTensor[] inputs, boolean requiresGrad) {
        super(data, shape);
        this.inputs = inputs;
        this.backwardFn = self -> {};
        this.requiresGrad = requiresGrad;
    }

    // ==================== фабрики ====================

    /**
     * Лист графа из данных: {@code requiresGrad = true} (веса, входы —
     * обычно хотят градиент).
     */
    public static AutoTensor of(float[] data, int... shape) {
        return new AutoTensor(data, shape, true);
    }

    /** Лист графа с явным флагом {@code requiresGrad}. */
    public static AutoTensor of(float[] data, boolean requiresGrad, int... shape) {
        return new AutoTensor(data, shape, requiresGrad);
    }

    /** Лист из готового {@link Tensor} ({@code requiresGrad = true}). */
    public static AutoTensor of(Tensor t) {
        return new AutoTensor(t.contiguous().data, t.shape(), true);
    }

    /** Лист из {@link Tensor} с явным флагом. */
    public static AutoTensor of(Tensor t, boolean requiresGrad) {
        return new AutoTensor(t.contiguous().data, t.shape(), requiresGrad);
    }

    /** Скаляр {@code [1]} (rank 1) с {@code requiresGrad = true}. */
    public static AutoTensor scalar(float v) {
        return new AutoTensor(new float[]{v}, new int[]{1}, true);
    }

    /** Константа (без градиента) из любого {@link Tensor}. */
    private static AutoTensor constant(Tensor t) {
        if (t instanceof AutoTensor at) return at;
        return new AutoTensor(t.contiguous().data, t.shape(), false);
    }

    // ==================== фабрики генерации по форме ====================

    /** Тензор из нулей заданной формы. */
    public static AutoTensor zeros(int... shape) {
        return new AutoTensor(new float[Tensor.size(shape)], shape, true);
    }

    /** Тензор из единиц заданной формы. */
    public static AutoTensor ones(int... shape) {
        float[] data = new float[Tensor.size(shape)];
        Arrays.fill(data, 1f);
        return new AutoTensor(data, shape, true);
    }

    /**
     * Тензор из случайных значений: нормальное распределение N(0, std²).
     *
     * @param std   стандартное отклонение
     * @param shape форма
     */
    public static AutoTensor randn(float std, int... shape) {
        return randn(new Random(), std, shape);
    }

    /** То же, с явным генератором (для воспроизводимости). */
    public static AutoTensor randn(Random rnd, float std, int... shape) {
        int n = Tensor.size(shape);
        float[] data = new float[n];
        for (int i = 0; i < n; i++) data[i] = (float) (rnd.nextGaussian() * std);
        return new AutoTensor(data, shape, true);
    }

    /** Тензор из случайных значений: равномерное U(min, max). */
    public static AutoTensor uniform(float min, float max, int... shape) {
        return uniform(new Random(), min, max, shape);
    }

    /** То же, с явным генератором. */
    public static AutoTensor uniform(Random rnd, float min, float max, int... shape) {
        int n = Tensor.size(shape);
        float[] data = new float[n];
        for (int i = 0; i < n; i++) data[i] = min + rnd.nextFloat() * (max - min);
        return new AutoTensor(data, shape, true);
    }

    /**
     * Xavier/Glorot uniform: U(-limit, limit), {@code limit = sqrt(6 / (fanIn + fanOut))}.
     *
     * <p>Для 2D-матрицы {@code [out][in]}: {@code fanOut = shape[0] = out},
     * {@code fanIn = size / fanOut = in}. Для 4D-свёртки
     * {@code [out][in][kh][kw]}: {@code fanOut = out}, {@code fanIn = in·kh·kw}.
     *
     * @param shape форма
     */
    public static AutoTensor xavier(int... shape) {
        return xavier(new Random(), shape);
    }

    /** Xavier с явным генератором. */
    public static AutoTensor xavier(Random rnd, int... shape) {
        if (shape.length != 2)
            throw new IllegalArgumentException("xavier: только 2D [in][out]");
        int fanIn = shape[0];
        int fanOut = shape[1];
        float limit = (float) Math.sqrt(6.0 / (fanIn + fanOut));
        return uniform(rnd, -limit, limit, shape);
    }

    /**
     * He/Kaiming normal: N(0, sqrt(2 / fanIn)²), для ReLU.
     *
     * <p>{@code fanIn = size / out} (для {@code [out][in]} — это {@code in}).
     *
     * @param shape форма
     */
    public static AutoTensor kaiming(int... shape) {
        return kaiming(new Random(), shape);
    }

    /** Kaiming с явным генератором. */
    public static AutoTensor kaiming(Random rnd, int... shape) {
        if (shape.length != 2)
            throw new IllegalArgumentException("kaiming: только 2D [in][out]");
        int fanIn = shape[0];
        float std = (float) Math.sqrt(2.0 / fanIn);
        return randn(rnd, std, shape);
    }

    // ==================== autograd-аксессоры ====================

    /** Градиент (может быть {@code null} до первого backward). */
    public Tensor grad() { return grad; }

    /** Нужно ли считать градиент по этому тензору. */
    public boolean requiresGrad() { return requiresGrad; }

    /** Явно включает/выключает вычисление градиента. */
    public AutoTensor setRequiresGrad(boolean v) {
        this.requiresGrad = v;
        return this;
    }

    // ==================== операции ====================

    /**
     * Поэлементное сложение с broadcast.
     *
     * <p>Backward: {@code grad} результата раздаётся обоим входам, но
     * сжимается через {@link Tensor#unbroadcast(int[])} к их исходным формам.
     */
    public AutoTensor add(Tensor other) {
        AutoTensor b = constant(other);
        int[] outShape = broadcastShape(this.shape, b.shape);
        Tensor outData = binaryOp(this, b, outShape, (x, y) -> x + y);

        AutoTensor out = new AutoTensor(outData.contiguous().data, outShape,
                new AutoTensor[]{this, b}, this.requiresGrad || b.requiresGrad);

        out.backwardFn = self -> {
            Tensor g = self.grad;   // contiguous, outShape
            this.grad = accum(this, g.unbroadcast(this.shape));
            b.grad = accum(b, g.unbroadcast(b.shape));
        };
        return out;
    }

    /**
     * Поэлементное вычитание с broadcast.
     */
    public AutoTensor sub(Tensor other) {
        AutoTensor b = constant(other);
        int[] outShape = broadcastShape(this.shape, b.shape);
        Tensor outData = binaryOp(this, b, outShape, (x, y) -> x - y);

        AutoTensor out = new AutoTensor(outData.contiguous().data, outShape,
                new AutoTensor[]{this, b}, this.requiresGrad || b.requiresGrad);

        out.backwardFn = self -> {
            Tensor g = self.grad;
            this.grad = accum(this, g.unbroadcast(this.shape));
            // для b: -unbroadcast(g)
            Tensor gB = neg(g.unbroadcast(b.shape));
            b.grad = accum(b, gB);
        };
        return out;
    }

    /**
     * Поэлементное умножение с broadcast.
     *
     * <p>Backward: {@code d(a*b)/da = b}, {@code d(a*b)/db = a}.
     */
    public AutoTensor mul(Tensor other) {
        AutoTensor b = constant(other);
        int[] outShape = broadcastShape(this.shape, b.shape);
        Tensor outData = binaryOp(this, b, outShape, (x, y) -> x * y);

        AutoTensor out = new AutoTensor(outData.contiguous().data, outShape,
                new AutoTensor[]{this, b}, this.requiresGrad || b.requiresGrad);

        out.backwardFn = self -> {
            Tensor g = self.grad;
            // grad_a = g * b (broadcast), затем unbroadcast к a.shape
            Tensor gA = binaryOp(g, b.broadcastTo(outShape), outShape, (x, y) -> x * y);
            this.grad = accum(this, gA.unbroadcast(this.shape));
            // grad_b = g * a (broadcast), затем unbroadcast к b.shape
            Tensor gB = binaryOp(g, this.broadcastTo(outShape), outShape, (x, y) -> x * y);
            b.grad = accum(b, gB.unbroadcast(b.shape));
        };
        return out;
    }

    /**
     * Поэлементное деление с broadcast.
     *
     * <p>Backward: {@code d(a/b)/da = 1/b}, {@code d(a/b)/db = -a/b²}.
     */
    public AutoTensor div(Tensor other) {
        AutoTensor b = constant(other);
        int[] outShape = broadcastShape(this.shape, b.shape);
        Tensor outData = binaryOp(this, b, outShape, (x, y) -> x / y);

        AutoTensor out = new AutoTensor(outData.contiguous().data, outShape,
                new AutoTensor[]{this, b}, this.requiresGrad || b.requiresGrad);

        out.backwardFn = self -> {
            Tensor g = self.grad;
            Tensor bBroad = b.broadcastTo(outShape);
            // grad_a = g / b
            Tensor gA = binaryOp(g, bBroad, outShape, (x, y) -> x / y);
            this.grad = accum(this, gA.unbroadcast(this.shape));
            // grad_b = -g * a / b²
            Tensor aBroad = this.broadcastTo(outShape);
            Tensor gB = binaryOp(g, aBroad, outShape, (x, y) -> x * y);
            gB = binaryOp(gB, bBroad, outShape, (x, y) -> x / (y * y));
            gB = neg(gB);
            b.grad = accum(b, gB.unbroadcast(b.shape));
        };
        return out;
    }

    /** Унарный минус. Backward: {@code -grad}. */
    public AutoTensor neg() {
        Tensor outData = Tensor.zeros(shape);
        int n = size();
        for (int f = 0; f < n; f++) {
            int[] idx = new int[shape.length];
            unflatten(f, shape, idx);
            outData.set(-get(idx), idx);
        }
        AutoTensor out = new AutoTensor(outData.data, shape,
                new AutoTensor[]{this}, this.requiresGrad);
        out.backwardFn = self -> {
            this.grad = accum(this, neg(self.grad));
        };
        return out;
    }

    /**
     * Матричное умножение 2D: {@code [N,K] × [K,M] -> [N,M]}.
     *
     * <p>Backward: {@code gradA = gradY · Bᵀ}, {@code gradB = Aᵀ · gradY}.
     */
    public AutoTensor matmul(Tensor other) {
        if (shape.length != 2 || other.shape().length != 2)
            throw new IllegalArgumentException("matmul: только 2D");
        AutoTensor b = constant(other);
        int N = shape[0], K = shape[1];
        int K2 = b.shape[0], M = b.shape[1];
        if (K != K2)
            throw new IllegalArgumentException(
                    "matmul: K=" + K + " != K2=" + K2);

        float[] outData = new float[N * M];
        for (int i = 0; i < N; i++) {
            for (int k = 0; k < K; k++) {
                float a_ik = get(i, k);
                for (int j = 0; j < M; j++) {
                    outData[i * M + j] += a_ik * b.get(k, j);
                }
            }
        }

        AutoTensor out = new AutoTensor(outData, new int[]{N, M},
                new AutoTensor[]{this, b}, this.requiresGrad || b.requiresGrad);

        out.backwardFn = self -> {
            Tensor g = self.grad;   // [N, M]
            // gradA = g · Bᵀ  [N, K]
            Tensor gA = matmulRaw(g, b.transpose());
            this.grad = accum(this, gA);
            // gradB = Aᵀ · g  [K, M]
            Tensor gB = matmulRaw(this.transpose(), g);
            b.grad = accum(b, gB);
        };
        return out;
    }

    /** ReLU: {@code max(0, x)}. Backward: пропускает градиент где {@code x > 0}. */
    public AutoTensor relu() {
        Tensor outData = Tensor.zeros(shape);
        int n = size();
        int[] idx = new int[shape.length];
        for (int f = 0; f < n; f++) {
            unflatten(f, shape, idx);
            float x = get(idx);
            outData.set(Math.max(0f, x), idx);
        }
        AutoTensor out = new AutoTensor(outData.data, shape,
                new AutoTensor[]{this}, this.requiresGrad);
        out.backwardFn = self -> {
            Tensor g = Tensor.zeros(shape);
            int[] id = new int[shape.length];
            for (int f = 0; f < n; f++) {
                unflatten(f, shape, id);
                if (get(id) > 0f) g.set(self.grad.get(id), id);
            }
            this.grad = accum(this, g);
        };
        return out;
    }

    /** Сигмоида: {@code 1 / (1 + e^{-x})}. Backward: {@code g · y · (1 − y)}. */
    public AutoTensor sigmoid() {
        Tensor outData = Tensor.zeros(shape);
        int n = size();
        int[] idx = new int[shape.length];
        for (int f = 0; f < n; f++) {
            unflatten(f, shape, idx);
            float x = get(idx);
            float y = 1f / (1f + (float) Math.exp(-x));
            outData.set(y, idx);
        }
        AutoTensor out = new AutoTensor(outData.data, shape,
                new AutoTensor[]{this}, this.requiresGrad);
        out.backwardFn = self -> {
            Tensor g = Tensor.zeros(shape);
            int[] id = new int[shape.length];
            for (int f = 0; f < n; f++) {
                unflatten(f, shape, id);
                float y = out.get(id);
                g.set(self.grad.get(id) * y * (1f - y), id);
            }
            this.grad = accum(this, g);
        };
        return out;
    }

    /** tanh. Backward: {@code g · (1 − y²)}. */
    public AutoTensor tanh() {
        Tensor outData = Tensor.zeros(shape);
        int n = size();
        int[] idx = new int[shape.length];
        for (int f = 0; f < n; f++) {
            unflatten(f, shape, idx);
            float x = get(idx);
            outData.set((float) Math.tanh(x), idx);
        }
        AutoTensor out = new AutoTensor(outData.data, shape,
                new AutoTensor[]{this}, this.requiresGrad);
        out.backwardFn = self -> {
            Tensor g = Tensor.zeros(shape);
            int[] id = new int[shape.length];
            for (int f = 0; f < n; f++) {
                unflatten(f, shape, id);
                float y = out.get(id);
                g.set(self.grad.get(id) * (1f - y * y), id);
            }
            this.grad = accum(this, g);
        };
        return out;
    }

    /** exp. Backward: {@code g · y}. */
    public AutoTensor exp() {
        Tensor outData = Tensor.zeros(shape);
        int n = size();
        int[] idx = new int[shape.length];
        for (int f = 0; f < n; f++) {
            unflatten(f, shape, idx);
            outData.set((float) Math.exp(get(idx)), idx);
        }
        AutoTensor out = new AutoTensor(outData.data, shape,
                new AutoTensor[]{this}, this.requiresGrad);
        out.backwardFn = self -> {
            Tensor g = Tensor.zeros(shape);
            int[] id = new int[shape.length];
            for (int f = 0; f < n; f++) {
                unflatten(f, shape, id);
                float y = out.get(id);
                g.set(self.grad.get(id) * y, id);
            }
            this.grad = accum(this, g);
        };
        return out;
    }

    /** log. Backward: {@code g / x}. */
    public AutoTensor log() {
        Tensor outData = Tensor.zeros(shape);
        int n = size();
        int[] idx = new int[shape.length];
        for (int f = 0; f < n; f++) {
            unflatten(f, shape, idx);
            outData.set((float) Math.log(get(idx)), idx);
        }
        AutoTensor out = new AutoTensor(outData.data, shape,
                new AutoTensor[]{this}, this.requiresGrad);
        out.backwardFn = self -> {
            Tensor g = Tensor.zeros(shape);
            int[] id = new int[shape.length];
            for (int f = 0; f < n; f++) {
                unflatten(f, shape, id);
                g.set(self.grad.get(id) / get(id), id);
            }
            this.grad = accum(this, g);
        };
        return out;
    }

    /**
     * Сумма всех элементов → скаляр формы {@code [1]}.
     * Backward: каждый элемент входа получает {@code grad} выхода.
     */
    public AutoTensor sum() {
        float s = 0f;
        int n = size();
        int[] idx = new int[shape.length];
        for (int f = 0; f < n; f++) {
            unflatten(f, shape, idx);
            s += get(idx);
        }
        AutoTensor out = new AutoTensor(new float[]{s}, new int[]{1},
                new AutoTensor[]{this}, this.requiresGrad);
        out.backwardFn = self -> {
            float g = self.grad.get(0);
            Tensor gIn = Tensor.zeros(shape);
            int[] id = new int[shape.length];
            for (int f = 0; f < n; f++) {
                unflatten(f, shape, id);
                gIn.set(g, id);
            }
            this.grad = accum(this, gIn);
        };
        return out;
    }

    /** Среднее всех элементов → скаляр {@code [1]}. Backward: {@code g / numel}. */
    public AutoTensor mean() {
        float s = 0f;
        int n = size();
        int[] idx = new int[shape.length];
        for (int f = 0; f < n; f++) {
            unflatten(f, shape, idx);
            s += get(idx);
        }
        AutoTensor out = new AutoTensor(new float[]{s / n}, new int[]{1},
                new AutoTensor[]{this}, this.requiresGrad);
        out.backwardFn = self -> {
            float g = self.grad.get(0) / n;
            Tensor gIn = Tensor.zeros(shape);
            int[] id = new int[shape.length];
            for (int f = 0; f < n; f++) {
                unflatten(f, shape, id);
                gIn.set(g, id);
            }
            this.grad = accum(this, gIn);
        };
        return out;
    }

    /**
     * Softmax по последней оси (2D). Backward: {@code g · (y − Σ(g·y)·y)}.
     */
    public AutoTensor softmax() {
        if (shape.length != 2)
            throw new IllegalStateException("softmax: только для 2D (batch × classes)");
        int rows = shape[0], cols = shape[1];
        float[] outData = new float[rows * cols];
        int[] rowIdx = new int[2];
        for (int r = 0; r < rows; r++) {
            rowIdx[0] = r;
            float max = Float.NEGATIVE_INFINITY;
            for (int c = 0; c < cols; c++) {
                rowIdx[1] = c;
                float v = get(rowIdx);
                if (v > max) max = v;
            }
            float sum = 0f;
            for (int c = 0; c < cols; c++) {
                rowIdx[1] = c;
                float e = (float) Math.exp(get(rowIdx) - max);
                outData[r * cols + c] = e;
                sum += e;
            }
            for (int c = 0; c < cols; c++) outData[r * cols + c] /= sum;
        }
        AutoTensor out = new AutoTensor(outData, shape,
                new AutoTensor[]{this}, this.requiresGrad);
        out.backwardFn = self -> {
            Tensor gIn = Tensor.zeros(shape);
            int[] ridx = new int[2];
            for (int r = 0; r < rows; r++) {
                ridx[0] = r;
                float dot = 0f;
                for (int c = 0; c < cols; c++) {
                    ridx[1] = c;
                    dot += self.grad.get(ridx) * out.get(ridx);
                }
                for (int c = 0; c < cols; c++) {
                    ridx[1] = c;
                    float y = out.get(ridx);
                    float gVal = self.grad.get(ridx);
                    gIn.set(y * (gVal - dot), ridx);
                }
            }
            this.grad = accum(this, gIn);
        };
        return out;
    }

    // ==================== backward ====================

    /**
     * Обратный проход от этого тензора.
     *
     * <p>Алгоритм:
     * <ol>
     *   <li>Топологическая сортировка (итеративная — стек не переполнится).</li>
     *   <li>Стартовый {@code grad} этого узла: 1 (скаляр) или единицы.</li>
     *   <li>Обход в обратном топо-порядке: для каждого узла вызываем
     *       {@code backwardFn.accept(node)}.</li>
     * </ol>
     */
    public void backward() {
        List<AutoTensor> topo = topoSort(this);
        if (this.grad == null) {
            this.grad = Tensor.zeros(shape);
        } else {
            // уже был — обнуляем стартовую точку (накопленные grad'ы с прошлого
            // backward должны быть сброшены через zeroGrad() до вызова)
        }
        if (size() == 1) {
            this.grad.set(1f, 0);
        } else {
            int n = size();
            int[] idx = new int[shape.length];
            for (int f = 0; f < n; f++) {
                unflatten(f, shape, idx);
                this.grad.set(1f, idx);
            }
        }
        for (int i = topo.size() - 1; i >= 0; i--) {
            topo.get(i).backwardFn.accept(topo.get(i));
        }
    }

    /**
     * Обнуляет градиенты всех узлов, достижимых из этого.
     * Вызывать перед каждым новым {@code backward()} в цикле обучения.
     */
    public void zeroGrad() {
        List<AutoTensor> topo = topoSort(this);
        for (AutoTensor t : topo) {
            if (t.grad != null) {
                int n = t.size();
                int[] idx = new int[t.shape.length];
                for (int f = 0; f < n; f++) {
                    unflatten(f, t.shape, idx);
                    t.grad.set(0f, idx);
                }
            }
        }
    }

    /** Итеративная топологическая сортировка (post-order). */
    private static List<AutoTensor> topoSort(AutoTensor root) {
        List<AutoTensor> out = new ArrayList<>();
        IdentityHashMap<AutoTensor, Boolean> visited = new IdentityHashMap<>();
        Deque<AutoTensor> stack = new ArrayDeque<>();
        Deque<AutoTensor> post = new ArrayDeque<>();

        stack.push(root);
        while (!stack.isEmpty()) {
            AutoTensor v = stack.pop();
            if (visited.containsKey(v)) continue;
            visited.put(v, Boolean.TRUE);
            post.push(v);
            for (AutoTensor in : v.inputs) {
                if (!visited.containsKey(in)) stack.push(in);
            }
        }
        while (!post.isEmpty()) out.add(post.pop());
        return out;
    }

    // ==================== внутреннее ====================

    /** Накопить градиент: {@code target.grad += add} (лениво создаёт). */
    private static Tensor accum(AutoTensor target, Tensor add) {
        if (target.grad == null) {
            target.grad = Tensor.zeros(target.shape);
        }
        Tensor g = target.grad;
        int n = target.size();
        int[] idx = new int[target.shape.length];
        for (int f = 0; f < n; f++) {
            unflatten(f, target.shape, idx);
            g.set(g.get(idx) + add.get(idx), idx);
        }
        return g;
    }

    /** Поэлементная бинарная операция с broadcast. Возвращает contiguous Tensor. */
    @FunctionalInterface
    private interface FloatOp { float apply(float a, float b); }

    private static Tensor binaryOp(Tensor a, Tensor b, int[] outShape, FloatOp op) {
        Tensor out = Tensor.zeros(outShape);
        int n = size(outShape);
        int[] idx = new int[outShape.length];
        Tensor aB = a.broadcastTo(outShape);
        Tensor bB = b.broadcastTo(outShape);
        for (int f = 0; f < n; f++) {
            unflatten(f, outShape, idx);
            out.set(op.apply(aB.get(idx), bB.get(idx)), idx);
        }
        return out;
    }

    private static Tensor neg(Tensor t) {
        Tensor out = Tensor.zeros(t.shape());
        int n = t.size();
        int[] idx = new int[t.shape().length];
        for (int f = 0; f < n; f++) {
            unflatten(f, t.shape(), idx);
            out.set(-t.get(idx), idx);
        }
        return out;
    }

    /** Чистое matmul 2D (без autograd) — для backward. */
    private static Tensor matmulRaw(Tensor a, Tensor b) {
        int N = a.shape()[0], K = a.shape()[1];
        int M = b.shape()[1];
        float[] out = new float[N * M];
        for (int i = 0; i < N; i++) {
            for (int k = 0; k < K; k++) {
                float aik = a.get(i, k);
                for (int j = 0; j < M; j++) {
                    out[i * M + j] += aik * b.get(k, j);
                }
            }
        }
        return Tensor.of(out, N, M);
    }

    /** Только для тестов: установить grad напрямую. */
    public void setGradForTest(Tensor g) { this.grad = g; }

    // ==================== переопределения views ====================

    // TODO: transpose/slice/broadcast/reshape — вернуть AutoTensor с backward.
    // Пока — не переопределяем (используется только Tensor-версия для backward).
}