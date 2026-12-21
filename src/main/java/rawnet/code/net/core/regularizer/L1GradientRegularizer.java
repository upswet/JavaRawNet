package rawnet.code.net.core.regularizer;

import lombok.NoArgsConstructor;
import rawnet.code.net.layers.Layer;
import rawnet.code.net.model.Model;

import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.util.Map;

/**
 * L1-регуляризатор: штраф за |θ|.
 *
 * <p><b>Формула.</b> {@code L = λ · Σ_i |θ_i|}.
 * Градиент: {@code g_i += λ · sign(θ_i)} (sign(0) = 0).
 *
 * <p><b>Простыми словами.</b> Тянет веса к нулю — способствует
 * разреженности (sparsity). В отличие от L2 (квадрат), L1 даёт
 * «обнуляющий» градиент: маленькие веса становятся ещё меньше
 * и в итоге ровно ноль. Часто используется для отбора признаков.
 *
 * <p><b>Как работает.</b> Реализует {@link GradientRegularizer}:
 * после {@code backward} добавляет {@code batchSize · λ · sign(θ)}
 * к градиентам (через {@code layer.weightArrays()} + {@code gradientArrays()}).
 * Множитель {@code batchSize} — потому что оптимизатор делит градиенты
 * на {@code batchSize}.
 *
 * <p><b>Сериализация.</b> Хранит только {@code lambda}.
 */
@NoArgsConstructor
public class L1GradientRegularizer implements GradientRegularizer {

    private float lambda;

    /**
     * @param lambda сила штрафа ({@code >= 0}); {@code 0} — no-op
     */
    public L1GradientRegularizer(float lambda) {
        if (lambda < 0f)
            throw new IllegalArgumentException("lambda >= 0, получено " + lambda);
        this.lambda = lambda;
    }

    public float lambda() { return lambda; }

    @Override
    public void apply(Model model, int batchSize) {
        if (model == null) throw new IllegalArgumentException("model == null");
        if (batchSize <= 0)
            throw new IllegalArgumentException("batchSize > 0, получено " + batchSize);
        if (lambda == 0f) return;

        float scale = lambda * batchSize;

        for (Map.Entry<String, Layer> e : model.layers().entrySet()) {
            Layer layer = e.getValue();
            float[][][] g = layer.gradientArrays();
            float[][][] w = layer.weightArrays();
            if (g.length != w.length) {
                throw new IllegalStateException(
                        "L1GradientRegularizer: у слоя '" + e.getKey() + "' ("
                                + layer.getClass().getSimpleName()
                                + ") grad=" + g.length + " != weight=" + w.length);
            }
            for (int i = 0; i < g.length; i++) {
                float[][] gi = g[i];
                float[][] wi = w[i];
                for (int r = 0; r < gi.length; r++) {
                    float[] gr = gi[r];
                    float[] wr = wi[r];
                    for (int c = 0; c < gr.length; c++) {
                        float wv = wr[c];
                        if (wv > 0f)       gr[c] += scale;
                        else if (wv < 0f)  gr[c] -= scale;
                        // wv == 0: sign(0) = 0 → градиент не меняется
                    }
                }
            }
        }
    }

    @Override
    public void save(DataOutputStream out) throws IOException {
        out.writeFloat(lambda);
    }

    @Override
    public void load(DataInputStream in) throws IOException {
        this.lambda = in.readFloat();
        if (this.lambda < 0f)
            throw new IOException("L1GradientRegularizer.load: lambda < 0: " + lambda);
    }
}