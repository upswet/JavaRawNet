package rawnet.code.net.layers.core;

import lombok.Getter;
import rawnet.code.net.TensorShape;
import rawnet.code.net.layers.Layer;
import rawnet.code.net.model.functional.Functional;

import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.util.Arrays;
import java.util.Objects;

/**
 * Замороженная обёртка над готовым {@link DenseLayer}.
 *
 * <p>Делегирует {@code forward} в {@code dense}, а {@code backward}
 * считает только градиент по входу ({@code Wᵀ·δ}) — <b>не</b> накапливает
 * {@code weightGrad}/{@code biasGrad} и не обновляет веса.
 *
 * <h2>Зачем</h2>
 * <ul>
 *   <li>Transfer learning — заморозить часть {@code Dense}-слоёв,
 *       обучить только голову;</li>
 *   <li>LoRA — заморозить {@code Dense} и поставить после него
 *       {@code LoRALayer};</li>
 *   <li>EWC — заморозить часть слоёв, пока остальные дообучаются;</li>
 *   <li>отладка — посмотреть поведение сети без обновления части слоёв.</li>
 * </ul>
 *
 * <p>Обратимость: {@link #unwrap()} возвращает исходный {@code DenseLayer}
 * с теми же весами — можно вставить обратно в модель и «разморозить».
 *
 * <h2>Пример</h2>
 * <pre>{@code
 * // Заморозить все Dense, кроме последнего (головы):
 * Sequence base = (Sequence) Model.load(path);
 * Layer[] layers = base.layersForPrint();
 * List<Layer> frozen = new ArrayList<>();
 * for (int i = 0; i < layers.length; i++) {
 *     Layer l = layers[i];
 *     if (l instanceof DenseLayer d && i < layers.length - 1) {
 *         frozen.add(new DenseFrozenLayer(d));
 *     } else {
 *         frozen.add(l);
 *     }
 * }
 * Sequence model = Sequence.ofLayers(frozen);
 * }</pre>
 *
 * <pre>{@code
 * // LoRA: заморозить Dense и добавить адаптер после него.
 * // См. rawnet.code.net.layers.adapters.LoRALayer.
 * }</pre>
 *
 * <h2>Сериализация</h2>
 * {@code save} пишет формы и вложенный {@code DenseLayer};
 * {@code load} читает их обратно и восстанавливает именно
 * {@code DenseFrozenLayer} (не {@code DenseLayer}). Разморозить —
 * {@link #unwrap()}.
 */

public class DenseFrozenLayer extends Layer {

    /** DTO слоя-обёртки над готовым {@link DenseLayer}. */
    public static class Dto extends Layer.Dto {
        /** Вложенный слой; не {@code null}. */
        public final DenseLayer dense;

        public Dto(DenseLayer dense) {
            this.dense = Objects.requireNonNull(dense, "dense");
        }

        @Override
        public Layer create(TensorShape inputShape) {
            if (!dense.inputShape().equals(inputShape))
                throw new IllegalArgumentException(
                        "DenseFrozenLayer.Dto: inputShape вложенного DenseLayer "
                                + dense.inputShape() + " не совпадает с формой предыдущего слоя "
                                + inputShape);
            return new DenseFrozenLayer(dense)
                    .setInputShape(dense.inputShape())
                    .setOutputShape(dense.outputShape())
                    .allocateBuffers();
        }
    }

    /** Вложенный слой; не {@code null} после инициализации. */
    @Getter
    private DenseLayer dense;

    private int inputSize;
    private float[] prevDelta;

    /** Пустой конструктор для рефлексии ({@code Functional.loadLayer}). */
    public DenseFrozenLayer() {}

    public DenseFrozenLayer(DenseLayer dense) {
        this.dense = Objects.requireNonNull(dense, "dense");
    }

    /** @return {@code this} для цепочек */
    public DenseFrozenLayer setDense(DenseLayer dense) {
        this.dense = Objects.requireNonNull(dense, "dense");
        return this;
    }

    /**
     * Возвращает исходный {@link DenseLayer} (с теми же весами). Можно
     * вставить обратно в модель — «разморозить».
     */
    public DenseLayer unwrap() { return dense; }

    /**
     * Валидирует, что {@code dense} задан и формы согласованы, выделяет
     * буфер {@code prevDelta}.
     *
     * @return {@code this}
     * @throws IllegalStateException    если {@code dense == null} или формы не заданы
     * @throws IllegalArgumentException если формы слоя не совпадают с формами {@code dense}
     */
    public Layer allocateBuffers() {
        if (dense == null)
            throw new IllegalStateException("DenseFrozenLayer.create: dense не задан");
        if (inputShape == null || outputShape == null)
            throw new IllegalStateException(
                    "DenseFrozenLayer.create: inputShape и outputShape должны быть заданы");
        if (!inputShape.equals(dense.inputShape()))
            throw new IllegalArgumentException(
                    "DenseFrozenLayer: inputShape " + inputShape
                            + " != dense.inputShape " + dense.inputShape());
        if (!outputShape.equals(dense.outputShape()))
            throw new IllegalArgumentException(
                    "DenseFrozenLayer: outputShape " + outputShape
                            + " != dense.outputShape " + dense.outputShape());
        this.inputSize = inputShape.size();
        this.prevDelta = new float[inputSize];
        return this;
    }

    /** Веса уже в {@code dense} — инициализация не нужна. */
    @Override
    public Layer initWeights(rawnet.code.net.core.activate.Activate activate) {
        return this;
    }

    /**
     * Прямой проход: делегирует во вложенный {@code dense}.
     *
     * @param input    входной вектор длины {@code inputShape.size()}
     * @param training пробрасывается в {@code dense.forward}
     * @return выход {@code dense}
     */
    @Override
    public float[] forward(float[] input, boolean training) {
        return dense.forward(input, training);
    }

    /**
     * Обратный проход: {@code prevDelta = Wᵀ·δ}, <b>без</b> накопления
     * {@code weightGrad}/{@code biasGrad} вложенного слоя.
     *
     * @param deltaNext градиент по выходу слоя
     * @return градиент по входу слоя
     * @throws IllegalStateException    если {@code dense.forward} не вызывался
     * @throws IllegalArgumentException если длина {@code deltaNext} не совпадает с выходом
     */
    @Override
    public float[] backward(float[] deltaNext) {
        if (deltaNext.length != outputShape.size())
            throw new IllegalArgumentException(
                    "DenseFrozenLayer.backward: ожидалось " + outputShape.size()
                            + ", получено " + deltaNext.length);

        // prevDelta = Wᵀ · δ. W = dense.weights[out][in], δ = deltaNext[out].
        Arrays.fill(prevDelta, 0f);
        float[][] W = dense.weights;
        for (int o = 0; o < deltaNext.length; o++) {
            float d = deltaNext[o];
            if (d == 0f) continue;
            float[] w = W[o];
            for (int i = 0; i < inputSize; i++) {
                prevDelta[i] += w[i] * d;
            }
        }
        return prevDelta;
    }

    /** Замороженный слой градиенты не накапливает — no-op. */
    @Override public void zeroGrad() {}

    /** Замороженный слой не обновляется — no-op. */
    @Override public void update(rawnet.code.net.core.optimizator.Optimizer optimizer, int batchSize) {}

    /** Замороженный слой не участвует в клипинге — {@code 0}. */
    @Override public double gradNormSq() { return 0.0; }

    /** Замороженный слой не участвует в клипинге — no-op. */
    @Override public void scaleGrad(float scale) {}

    /**
     * Сохраняет: формы (через {@code super.save}) и вложенный
     * {@code DenseLayer}.
     */
    @Override
    public void save(DataOutputStream out) throws IOException {
        super.save(out);
        if (dense == null)
            throw new IOException("DenseFrozenLayer.save: dense == null");
        dense.save(out);
    }

    /**
     * Загружает: формы (через {@code super.load}), вложенный
     * {@code DenseLayer} (через {@link Functional#loadLayer}), затем
     * проверяет согласованность форм.
     */
    @Override
    public void load(DataInputStream in) throws IOException {
        super.load(in);
        Layer loaded = Functional.loadLayer(in);
        if (!(loaded instanceof DenseLayer d))
            throw new IOException(
                    "DenseFrozenLayer.load: ожидался DenseLayer, получен "
                            + loaded.getClass().getName());
        this.dense = d;
        allocateBuffers();
    }
}