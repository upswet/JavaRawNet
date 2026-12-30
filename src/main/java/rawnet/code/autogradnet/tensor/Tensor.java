package rawnet.code.autogradnet.tensor;

import java.util.Arrays;

/**
 * Тензор: плоский {@code float[]} + метаданные (форма, strides, offset).
 *
 * <p>Данные хранятся в одном непрерывном буфере {@code data}. Логическая
 * многомерность задаётся тройкой:
 * <ul>
 *   <li>{@code shape} — размер по каждой оси;</li>
 *   <li>{@code strides} — сколько элементов буфера пропустить при сдвиге
 *       на +1 по каждой оси;</li>
 *   <li>{@code offset} — с какого элемента буфера начинается логический
 *       элемент {@code [0,0,...]}.</li>
 * </ul>
 * Адрес элемента с индексами {@code (i₀, i₁, ..., iₖ)}:
 * <pre>
 *   flat = offset + i₀·strides[0] + i₁·strides[1] + ... + iₖ·strides[k]
 * </pre>
 *
 * <p><b>Strided view.</b> Несколько тензоров могут смотреть в один буфер,
 * но видеть разные «логические» массивы. {@code transpose}, {@code slice},
 * {@code broadcastTo} меняют только метаданные (O(1)), не копируя данные.
 *
 * <p><b>Contiguous.</b> Тензор contiguous, если его элементы лежат в буфере
 * подряд в порядке row-major обхода — т.е. {@code strides == canonicalStrides(shape)}
 * и {@code offset == 0}. Только для contiguous работает {@link #reshape(int...)}.
 *
 * <p><b>Что здесь НЕТ.</b> Математики ({@code add}, {@code mul}, {@code matmul},
 * {@code relu}, ...) и autograd ({@code grad}, {@code backward}) — они в
 * {@code AutoTensor} (наследник). Здесь — только данные, доступ и views.
 *
 * <p><b>Мутабельность.</b> {@code data} — мутабельный (через {@link #set}),
 * но структура ({@code shape}, {@code strides}, {@code offset}) — неизменна
 * после создания. Views создают <b>новый</b> {@code Tensor} с другими
 * метаданными, но тем же буфером.
 */
public class Tensor {

    /** Плоский буфер (общий для всех views). */
    public final float[] data;

    /** С какого элемента буфера начинается логический {@code [0,...,0]}. */
    protected final int offset;

    /** Размер по каждой оси. */
    protected final int[] shape;

    /** Шаг по каждой оси (в элементах буфера). */
    protected final int[] strides;

    // ==================== конструкторы ====================

    /**
     * Создаёт contiguous-тензор из нулей заданной формы.
     *
     * @param shape размеры по осям; произведение — число элементов
     */
    public Tensor(int... shape) {
        this.shape = shape.clone();
        this.offset = 0;
        this.strides = canonicalStrides(this.shape);
        this.data = new float[size(this.shape)];
    }

    /**
     * Создаёт contiguous-тензор из готовых данных.
     *
     * @param data  значения (копируются)
     * @param shape форма; {@code size(shape) == data.length}
     * @throws IllegalArgumentException если {@code data.length != size(shape)}
     */
    public Tensor(float[] data, int... shape) {
        this.shape = shape.clone();
        this.offset = 0;
        this.strides = canonicalStrides(this.shape);
        int expected = size(this.shape);
        if (data.length != expected)
            throw new IllegalArgumentException(
                    "data.length=" + data.length + " != size(shape)=" + expected);
        this.data = data.clone();
    }

    /**
     * Внутренний конструктор для views (без копирования буфера).
     */
    protected Tensor(float[] data, int offset, int[] shape, int[] strides) {
        this.data = data;
        this.offset = offset;
        this.shape = shape;
        this.strides = strides;
    }

    // ==================== фабрики ====================

    /** Тензор из нулей заданной формы. */
    public static Tensor zeros(int... shape) { return new Tensor(shape); }

    /** Тензор из готовых данных. */
    public static Tensor of(float[] data, int... shape) { return new Tensor(data, shape); }

    /** Скаляр формы {@code [1]} (rank 1). */
    public static Tensor scalar(float v) { return new Tensor(new float[]{v}, 1); }

    // ==================== доступ ====================

    /**
     * Читает элемент по многомерному индексу.
     *
     * @param i индексы по осям; {@code i.length == shape.length}
     * @throws ArrayIndexOutOfBoundsException если индекс вне формы
     */
    public float get(int... i) {
        checkIndex(i);
        int f = offset;
        for (int k = 0; k < i.length; k++) f += i[k] * strides[k];
        return data[f];
    }

    /**
     * Записывает элемент по многомерному индексу.
     *
     * @throws ArrayIndexOutOfBoundsException если индекс вне формы
     */
    public void set(float v, int... i) {
        checkIndex(i);
        int f = offset;
        for (int k = 0; k < i.length; k++) f += i[k] * strides[k];
        data[f] = v;
    }

    /** Число логических элементов (произведение shape). */
    public int size() { return size(shape); }

    /** Копия формы. */
    public int[] shape() { return shape.clone(); }

    /** Копия strides. */
    public int[] strides() { return strides.clone(); }

    /** Offset (для отладки). */
    public int offset() { return offset; }

    /** Размерность (ранг) — число осей. */
    public int rank() { return shape.length; }

    // ==================== views (O(1), без копирования) ====================

    /**
     * Транспонирование 2D-тензора: меняет shape и strides местами.
     * Буфер и offset — те же. O(1).
     *
     * @throws IllegalStateException если ранг != 2
     */
    public Tensor transpose() {
        if (shape.length != 2)
            throw new IllegalStateException(
                    "transpose: только для 2D, получено rank=" + shape.length);
        return new Tensor(data, offset,
                new int[]{shape[1], shape[0]},
                new int[]{strides[1], strides[0]});
    }

    /**
     * Срез по одной оси: {@code [start, end)}. O(1) — новый offset, shape.
     * Буфер тот же.
     *
     * @param axis  ось (0..rank-1)
     * @param start начало (включительно)
     * @param end   конец (исключительно)
     * @throws IllegalArgumentException если {@code axis} вне диапазона или
     *                                  {@code start/end} вне оси
     */
    public Tensor slice(int axis, int start, int end) {
        if (axis < 0 || axis >= shape.length)
            throw new IllegalArgumentException(
                    "slice: axis=" + axis + " вне [0, " + shape.length + ")");
        if (start < 0 || end > shape[axis] || start >= end)
            throw new IllegalArgumentException(
                    "slice: [" + start + ", " + end + ") вне [0, " + shape[axis] + ")");

        int[] newShape = shape.clone();
        newShape[axis] = end - start;
        int newOffset = offset + start * strides[axis];
        return new Tensor(data, newOffset, newShape, strides);
    }

    /**
     * Broadcast-вью к заданной форме. O(1) — меняет shape/strides,
     * данные не копируются. Ось, которая растягивается, получает stride = 0
     * (читается один и тот же элемент буфера).
     *
     * <p>Правила — как в NumPy: формы выравниваются по правому краю; ось,
     * где у исходного тензора размер 1 (или её нет), растягивается до
     * размера другой стороны.
     *
     * @param newShape целевая форма; должна быть broadcast-совместима
     * @throws IllegalArgumentException если формы несовместимы
     */
    public Tensor broadcastTo(int... newShape) {
        int[] target = broadcastShape(shape, newShape);
        // target должен совпасть с newShape (если newShape шире — broadcastShape
        // вернёт max; если уже — ошибка уже в broadcastShape)
        if (!Arrays.equals(target, newShape))
            throw new IllegalArgumentException(
                    "broadcastTo: результат " + Arrays.toString(target)
                            + " != запрошенный " + Arrays.toString(newShape));

        int[] st = new int[newShape.length];
        int shift = newShape.length - shape.length;
        for (int i = 0; i < newShape.length; i++) {
            if (i < shift) {
                st[i] = 0;                              // новая ведущая ось
            } else if (shape[i - shift] == 1) {
                st[i] = 0;                              // растягиваем
            } else {
                st[i] = strides[i - shift];             // как было
            }
        }
        return new Tensor(data, offset, newShape.clone(), st);
    }

    /**
     * Меняет форму без изменения данных. Только для contiguous-тензора.
     * O(1) — новые shape/strides, буфер тот же.
     *
     * @throws IllegalStateException если тензор не contiguous
     * @throws IllegalArgumentException если {@code size(newShape) != size()}
     */
    public Tensor reshape(int... newShape) {
        if (!isContiguous())
            throw new IllegalStateException(
                    "reshape: тензор не contiguous (нужен .contiguous() сначала)");
        int expected = size(newShape);
        if (expected != size())
            throw new IllegalArgumentException(
                    "reshape: size=" + expected + " != " + size());
        return new Tensor(data, 0, newShape.clone(), canonicalStrides(newShape));
    }

    // ==================== contiguous ====================

    /**
     * Тензор contiguous, если элементы лежат в буфере подряд в порядке
     * row-major обхода: {@code strides == canonicalStrides(shape)} и
     * {@code offset == 0}.
     */
    public boolean isContiguous() {
        if (offset != 0) return false;
        int[] expected = canonicalStrides(shape);
        return Arrays.equals(strides, expected);
    }

    /**
     * Возвращает contiguous-версию: если уже contiguous — {@code this};
     * иначе — <b>новый</b> {@code Tensor} с копией данных (O(numel)).
     */
    public Tensor contiguous() {
        if (isContiguous()) return this;
        int n = size();
        float[] copy = new float[n];
        int[] idx = new int[shape.length];
        for (int f = 0; f < n; f++) {
            unflatten(f, shape, idx);
            copy[f] = get(idx);
        }
        return new Tensor(copy, shape.clone());
    }

    // ==================== unbroadcast (для Этапа 2) ====================

    /**
     * Сжимает градиент формы {@code this.shape} обратно к {@code targetShape},
     * суммируя по осям, которые были растянуты при broadcast.
     *
     * <p>Заготовка для backward broadcast-операций (AutoTensor). Пример:
     * {@code grad [3,4]} → {@code targetShape [1,4]} — суммируем по оси 0.
     *
     * @param targetShape целевая форма (уже broadcast-совместима)
     * @return новый contiguous-тензор формы {@code targetShape}
     */
    public Tensor unbroadcast(int[] targetShape) {
        int[] checked = broadcastShape(shape, targetShape);
        if (!Arrays.equals(checked, shape))
            throw new IllegalArgumentException(
                    "unbroadcast: this.shape " + Arrays.toString(shape)
                            + " не broadcast-совместима с " + Arrays.toString(targetShape));

        int n = size();
        float[] out = new float[size(targetShape)];
        int[] idx = new int[shape.length];
        int[] tIdx = new int[targetShape.length];
        for (int f = 0; f < n; f++) {
            unflatten(f, shape, idx);
            project(idx, targetShape, tIdx);
            out[flatten(tIdx, targetShape)] += get(idx);
        }
        return new Tensor(out, targetShape.clone());
    }

    // ==================== статические утилиты ====================

    /** Произведение размеров формы (numel). */
    public static int size(int[] shape) {
        int n = 1;
        for (int d : shape) n *= d;
        return n;
    }

    /**
     * Канонические strides для row-major: {@code strides[i] = prod(shape[i+1..])}.
     */
    public static int[] canonicalStrides(int[] shape) {
        int[] r = new int[shape.length];
        int acc = 1;
        for (int i = shape.length - 1; i >= 0; i--) {
            r[i] = acc;
            acc *= shape[i];
        }
        return r;
    }

    /**
     * Вычисляет итоговую форму broadcast двух форм (NumPy-правила):
     * выравнивание по правому краю; размер 1 растягивается до размера
     * другой стороны; отсутствующая ось = 1.
     *
     * @throws IllegalArgumentException если формы несовместимы
     */
    public static int[] broadcastShape(int[] a, int[] b) {
        int rank = Math.max(a.length, b.length);
        int[] out = new int[rank];
        for (int i = 0; i < rank; i++) {
            int ai = i < rank - a.length ? 1 : a[i - (rank - a.length)];
            int bi = i < rank - b.length ? 1 : b[i - (rank - b.length)];
            if (ai == bi)         out[i] = ai;
            else if (ai == 1)     out[i] = bi;
            else if (bi == 1)     out[i] = ai;
            else throw new IllegalArgumentException(
                        "broadcast: несовместимые формы "
                                + Arrays.toString(a) + " и " + Arrays.toString(b));
        }
        return out;
    }

    /** Плоский индекс → многомерный (row-major). */
    public static void unflatten(int flat, int[] shape, int[] out) {
        for (int i = shape.length - 1; i >= 0; i--) {
            out[i] = flat % shape[i];
            flat /= shape[i];
        }
    }

    /** Многомерный индекс → плоский (row-major). */
    public static int flatten(int[] idx, int[] shape) {
        int f = 0;
        for (int i = 0; i < shape.length; i++) f = f * shape[i] + idx[i];
        return f;
    }

    /**
     * Проецирует многомерный индекс из более широкой формы в более узкую:
     * по осям, где {@code targetShape} равен 1, индекс становится 0;
     * «лишние» ведущие оси игнорируются. Используется в {@link #unbroadcast}.
     */
    public static void project(int[] fullIdx, int[] targetShape, int[] out) {
        int shift = fullIdx.length - targetShape.length;
        for (int k = 0; k < targetShape.length; k++) {
            out[k] = (targetShape[k] == 1) ? 0 : fullIdx[shift + k];
        }
    }

    // ==================== внутреннее ====================

    private void checkIndex(int[] i) {
        if (i.length != shape.length)
            throw new ArrayIndexOutOfBoundsException(
                    "ожидалось " + shape.length + " индексов, получено " + i.length);
        for (int k = 0; k < i.length; k++) {
            if (i[k] < 0 || i[k] >= shape[k])
                throw new ArrayIndexOutOfBoundsException(
                        "индекс [" + k + "]=" + i[k] + " вне [0, " + shape[k] + ")");
        }
    }

    @Override
    public String toString() {
        return "Tensor(shape=" + Arrays.toString(shape)
                + ", size=" + size()
                + ", offset=" + offset
                + ", strides=" + Arrays.toString(strides) + ")";
    }

}