package rawnet.code.net.layers.adapters;

import lombok.Setter;
import lombok.experimental.Accessors;
import rawnet.code.net.TensorShape;
import rawnet.code.net.core.activate.Activate;
import rawnet.code.net.core.optimizator.Optimizer;
import rawnet.code.net.layers.Layer;
import rawnet.code.net.layers.core.DenseFrozenLayer;
import rawnet.code.net.layers.core.DenseLayer;
import rawnet.code.net.layers.structure.ModelLayer;
import rawnet.code.net.model.functional.Functional;

import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.util.Arrays;
import java.util.Random;
import java.util.concurrent.ThreadLocalRandom;

/**
 * Low-rank адаптер-дельта: {@code y = (alpha / rank) · B · A · x}.
 *
 * <p>{@code A: [rank][inSize]}, {@code B: [outSize][rank]},
 * {@code inSize = inputShape.size()}, {@code outSize = outputShape.size()}.
 * Обучаемые {@code A}, {@code B}.
 *
 * <h2>Зачем</h2>
 * Оригинальная LoRA (Hu et al., 2021): к замороженному линейному слою
 * {@code W·x + b} добавляется низкоранговая поправка
 * {@code (α/r)·B·A·x}, действующая на <b>вход</b> {@code x}:
 *
 * <pre>
 *   y = W·x + b + (α/r)·B·A·x
 *     = [DenseFrozen(x)]  +  [LoRADenseAdapterLayer(x)]
 * </pre>
 *
 * <p>Сам слой хранит только {@code A}/{@code B} и делает только дельту.
 * {@code W·x + b} — ответственность {@code DenseFrozen}. Сложение — на
 * уровне {@code Functional} (через {@code Merge.ADD}) или через
 * обёртку-слой (например, {@code ModelLoRALayer}).
 *
 * <h2>Инициализация</h2>
 * {@code A} ~ Xavier, {@code B = 0} — на старте {@code B·A = 0}.
 *
 * <h2>Сериализация</h2>
 * {@code save}: формы, {@code rank}, {@code alpha}, {@code A}, {@code B}.
 */
@Accessors(chain = true)
public class LoRALayer extends Layer {

    /** DTO LoRA-дельта-слоя. */
    public static class Dto extends Layer.Dto {
        /** Ранг адаптера; {@code >= 1}. */
        public final int rank;
        /** {@code scale = alpha / rank}; {@code alpha > 0}. */
        public final float alpha;
        /** Форма выхода (пространство выхода Dense, к которому применяется LoRA). */
        public final TensorShape outputShape;

        public Dto(int rank, float alpha, TensorShape outputShape) {
            if (rank < 1)
                throw new IllegalArgumentException("LoRA: rank >= 1, получено " + rank);
            if (alpha <= 0f)
                throw new IllegalArgumentException("LoRA: alpha > 0, получено " + alpha);
            if (outputShape == null)
                throw new IllegalArgumentException("LoRA: outputShape == null");
            this.rank = rank;
            this.alpha = alpha;
            this.outputShape = outputShape;
        }

        /** Удобная перегрузка: {@code outSize} → {@code flat(outSize)}. */
        public Dto(int rank, float alpha, int outSize) {
            this(rank, alpha, TensorShape.flat(outSize));
        }

        @Override
        public Layer create(TensorShape inputShape) {
            return new LoRALayer()
                    .setRank(rank)
                    .setAlpha(alpha)
                    .setInputShape(inputShape)
                    .setOutputShape(outputShape)
                    .allocateBuffers().initWeights(null);
        }
    }

    @Setter private int rank;
    @Setter private float alpha;

    private int inSize, outSize;
    private float loraScale;

    /** Обучаемая матрица {@code [rank][inSize]}; Xavier. */
    public float[][] A;
    /** Обучаемая матрица {@code [outSize][rank]}; ноль. */
    public float[][] B;
    /** Накопитель градиентов для {@code A}. */
    public float[][] AG;
    /** Накопитель градиентов для {@code B}. */
    public float[][] BG;

    private transient float[] inputRef;
    private float[] ax;
    private float[] btd;
    private float[] output;
    private float[] prevDelta;

    public LoRALayer() {}

    public Layer allocateBuffers() {
        if (inputShape == null || outputShape == null)
            throw new IllegalStateException("LoRADenseAdapterLayer.create: формы не заданы");
        if (rank < 1)
            throw new IllegalArgumentException("LoRADenseAdapterLayer: rank >= 1, получено " + rank);
        if (alpha <= 0f)
            throw new IllegalArgumentException("LoRADenseAdapterLayer: alpha > 0, получено " + alpha);

        this.inSize  = inputShape.size();
        this.outSize = outputShape.size();
        this.loraScale = alpha / rank;

        this.A  = new float[rank][inSize];
        this.B  = new float[outSize][rank];
        this.AG = new float[rank][inSize];
        this.BG = new float[outSize][rank];

        this.ax        = new float[rank];
        this.btd       = new float[rank];
        this.output    = new float[outSize];
        this.prevDelta = new float[inSize];
        return this;
    }

    @Override
    public Layer initWeights(Activate activate) {
        float limit = Layer.initLimit(null, inSize, rank);
        Random rnd = ThreadLocalRandom.current();
        for (int j = 0; j < rank; j++) {
            float[] a = A[j];
            for (int i = 0; i < inSize; i++) a[i] = rnd.nextFloat() * 2 * limit - limit;
        }
        for (int i = 0; i < outSize; i++) Arrays.fill(B[i], 0f);
        return this;
    }

    /** {@code y = scale · B · A · x}. */
    @Override
    public float[] forward(float[] input, boolean training) {
        if (input.length != inSize)
            throw new IllegalArgumentException(
                    "LoRADenseAdapterLayer.forward: ожидалось " + inSize + ", получено " + input.length);
        this.inputRef = input;

        for (int j = 0; j < rank; j++) {
            float s = 0f;
            float[] a = A[j];
            for (int i = 0; i < inSize; i++) s += a[i] * input[i];
            ax[j] = s;
        }
        for (int i = 0; i < outSize; i++) {
            float s = 0f;
            float[] b = B[i];
            for (int j = 0; j < rank; j++) s += b[j] * ax[j];
            output[i] = loraScale * s;
        }
        return output;
    }

    /** {@code dIn = scale · Aᵀ · Bᵀ · δ}; {@code dA}, {@code dB} копятся. */
    @Override
    public float[] backward(float[] deltaNext) {
        if (deltaNext.length != outSize)
            throw new IllegalArgumentException(
                    "LoRADenseAdapterLayer.backward: ожидалось " + outSize + ", получено " + deltaNext.length);
        if (inputRef == null)
            throw new IllegalStateException("LoRADenseAdapterLayer.backward: forward не был вызван");

        for (int j = 0; j < rank; j++) {
            float s = 0f;
            for (int i = 0; i < outSize; i++) s += B[i][j] * deltaNext[i];
            btd[j] = s;
        }

        Arrays.fill(prevDelta, 0f);
        for (int j = 0; j < rank; j++) {
            float s = loraScale * btd[j];
            if (s == 0f) continue;
            float[] a = A[j];
            for (int i = 0; i < inSize; i++) prevDelta[i] += s * a[i];
        }

        for (int i = 0; i < outSize; i++) {
            float s = loraScale * deltaNext[i];
            if (s == 0f) continue;
            float[] bg = BG[i];
            for (int j = 0; j < rank; j++) bg[j] += s * ax[j];
        }

        for (int j = 0; j < rank; j++) {
            float s = loraScale * btd[j];
            if (s == 0f) continue;
            float[] ag = AG[j];
            for (int i = 0; i < inSize; i++) ag[i] += s * inputRef[i];
        }
        return prevDelta;
    }

    @Override public void zeroGrad() {
        for (float[] r : AG) Arrays.fill(r, 0f);
        for (float[] r : BG) Arrays.fill(r, 0f);
    }

    @Override public void update(Optimizer optimizer, int batchSize) {
        if (batchSize <= 0)
            throw new IllegalArgumentException("batchSize должен быть > 0, получено " + batchSize);
        optimizer.updateWeights(A, AG, batchSize);
        optimizer.updateWeights(B, BG, batchSize);
    }

    @Override public double gradNormSq() {
        double s = 0;
        for (float[] r : AG) for (float v : r) s += v * v;
        for (float[] r : BG) for (float v : r) s += v * v;
        return s;
    }

    @Override public void scaleGrad(float factor) {
        for (float[] r : AG) for (int i = 0; i < r.length; i++) r[i] *= factor;
        for (float[] r : BG) for (int i = 0; i < r.length; i++) r[i] *= factor;
    }

    @Override
    public void save(DataOutputStream out) throws IOException {
        super.save(out);
        out.writeInt(rank);
        out.writeFloat(alpha);
        for (float[] row : A) for (float v : row) out.writeFloat(v);
        for (float[] row : B) for (float v : row) out.writeFloat(v);
    }

    @Override
    public void load(DataInputStream in) throws IOException {
        super.load(in);
        this.rank = in.readInt();
        this.alpha = in.readFloat();
        allocateBuffers();
        for (float[] row : A) for (int i = 0; i < row.length; i++) row[i] = in.readFloat();
        for (float[] row : B) for (int i = 0; i < row.length; i++) row[i] = in.readFloat();
    }

    /**
     * Собрать {@link ModelLayer} — композит «замороженный Dense + LoRA-дельта».
     *
     * <p>Внутри — {@code Functional}:
     * <pre>
     *   input → DenseFrozen(dense) → hMain
     *         → LoRALayer(rank, alpha) → hDelta
     *   y = hMain + hDelta
     * </pre>
     *
     * <p>Возвращает {@link ModelLayer} с {@code trainable=true}: LoRA-адаптер
     * обучается, {@code DenseFrozen} внутри — нет (он заморожен по своей
     * природе).
     *
     * <p><b>Зачем.</b> {@code Sequence} — линейный стек, не умеет складывать
     * ветви. {@code ModelLayer} — один слой (можно вставить в {@code Sequence}),
     * внутри — {@code Functional} с параллельными ветвями.
     *
     * @param dense замороженный Dense (с уже загруженными весами); не {@code null}
     * @param rank  ранг LoRA; {@code >= 1}
     * @param alpha гиперпараметр LoRA; {@code > 0}
     * @return {@link ModelLayer}, готовый к вставке в {@code Sequence}
     */
    public static ModelLayer from(DenseLayer dense, int rank, float alpha) {
        if (dense == null)
            throw new IllegalArgumentException("LoRA.from: dense == null");
        if (rank < 1)
            throw new IllegalArgumentException("LoRA.from: rank >= 1, получено " + rank);
        if (alpha <= 0f)
            throw new IllegalArgumentException("LoRA.from: alpha > 0, получено " + alpha);

        Functional.Builder b = Functional.builder(dense.inputShape());
        Functional.Node in = b.input();

        Functional.Node hMain  = b.layer(new DenseFrozenLayer.Dto(dense), in);
        Functional.Node hDelta = b.layer(new LoRALayer.Dto(rank, alpha, dense.outputShape()), in);
        Functional.Node y      = b.add(hMain, hDelta);
        Functional inner       = b.output(y);

        return (ModelLayer) new ModelLayer()
                .setModel(inner)
                .setTrainable(true)          // LoRA обучается; DenseFrozen — нет (по природе)
                .setInputShape(dense.inputShape())
                .setOutputShape(dense.outputShape())
                .allocateBuffers();
    }
}