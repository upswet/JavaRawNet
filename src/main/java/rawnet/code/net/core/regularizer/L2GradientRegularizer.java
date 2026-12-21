package rawnet.code.net.core.regularizer;

import lombok.NoArgsConstructor;
import rawnet.code.net.layers.Layer;
import rawnet.code.net.model.Model;

import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.util.Map;

/**
 * L2-регуляризатор: штраф за квадрат веса.
 *
 * <p><b>Формула.</b> {@code L = (λ/2) · Σ_i θ_i²}.
 * Градиент: {@code g_i += λ · θ_i}.
 *
 * <p><b>Простыми словами.</b> Тянет веса к нулю пропорционально их
 * величине — способствует уменьшению весов (weight decay). Для SGD
 * это эквивалентно классическому weight decay (без decoupled-варианта,
 * как у AdamW). В отличие от L1, не обнуляет — просто «поджимает».
 *
 * <p><b>Сериализация.</b> Хранит только {@code lambda}.
 */
@NoArgsConstructor
public class L2GradientRegularizer implements GradientRegularizer {

    private float lambda;

    public L2GradientRegularizer(float lambda) {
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
                        "L2GradientRegularizer: у слоя '" + e.getKey() + "' ("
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
                        gr[c] += scale * wr[c];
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
            throw new IOException("L2GradientRegularizer.load: lambda < 0: " + lambda);
    }
}