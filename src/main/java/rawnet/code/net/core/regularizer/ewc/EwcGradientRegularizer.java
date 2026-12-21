package rawnet.code.net.core.regularizer.ewc;

import lombok.NoArgsConstructor;
import rawnet.code.net.core.regularizer.GradientRegularizer;
import rawnet.code.net.layers.Layer;
import rawnet.code.net.model.Model;

import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.util.Map;

/**
 * EWC-регуляризатор: штраф за изменение важных весов.
 *
 * <p><b>Формула.</b> {@code L_ewc = (λ/2) · Σ_i F_i · (θ_i − θ*_i)²}.
 * Градиент по {@code θ_i}: {@code λ · F_i · (θ_i − θ*_i)}.
 *
 * <p><b>Реализует {@link GradientRegularizer}.</b> {@link #apply(Model, int)}
 * добавляет {@code batchSize · λ · F · (θ − θ*)} к накопленным градиентам
 * (через {@code layer.gradientArrays()}). Множитель {@code batchSize} —
 * потому что оптимизатор делит градиенты на {@code batchSize}; в итоге
 * эффективный штраф равен {@code λ · F · (θ − θ*)} и не зависит от
 * размера батча.
 *
 * <p><b>Ключи.</b> Как в {@link Fisher} / {@link Model#layers()}:
 * {@code Sequence} → {@code "layer" + index}, {@code Functional} →
 * {@code node.name}.
 *
 * <p><b>Слои, которых нет в {@code Fisher}.</b> Пропускаются (например,
 * слой добавлен после {@link FisherInformation#compute}). Если у слоя
 * изменилось число массивов параметров — {@link IllegalStateException}.
 */
@NoArgsConstructor
public final class EwcGradientRegularizer implements GradientRegularizer {

    private Fisher fisher;
    private float lambda;

    /**
     * @param fisher результат {@link FisherInformation#compute}; не {@code null}
     * @param lambda сила штрафа ({@code >= 0}); {@code 0} — no-op
     */
    public EwcGradientRegularizer(Fisher fisher, float lambda) {
        if (fisher == null) throw new IllegalArgumentException("fisher == null");
        if (lambda < 0f)
            throw new IllegalArgumentException("lambda >= 0, получено " + lambda);
        this.fisher = fisher;
        this.lambda = lambda;
    }

    /** @return {@link Fisher}, использованный при создании. */
    public Fisher fisher() { return fisher; }

    /** @return сила штрафа. */
    public float lambda() { return lambda; }

    /**
     * {@inheritDoc}
     *
     * <p>Для каждого слоя (по ключу из {@link Model#layers()}):
     * {@code grad[i][r][c] += batchSize · λ · F[i][r][c] · (θ[i][r][c] − θ*[i][r][c])}.
     *
     * @throws IllegalArgumentException если {@code batchSize <= 0}
     * @throws IllegalStateException    если у слоя изменилось число
     *                                  массивов параметров (несовместимость
     *                                  с {@code Fisher})
     */
    @Override
    public void apply(Model model, int batchSize) {
        if (model == null) throw new IllegalArgumentException("model == null");
        if (batchSize <= 0)
            throw new IllegalArgumentException("batchSize > 0, получено " + batchSize);
        if (lambda == 0f) return;

        Map<String, float[][][]> fMap = fisher.fisher();
        Map<String, float[][][]> tMap = fisher.thetaStar();

        // batchSize · λ: оптимизатор разделит на batchSize, эффективно
        // получится λ · F · (θ − θ*) — не зависит от размера батча.
        float scale = lambda * batchSize;

        for (Map.Entry<String, Layer> e : model.layers().entrySet()) {
            String key = e.getKey();
            Layer layer = e.getValue();

            float[][][] f = fMap.get(key);
            float[][][] t = tMap.get(key);
            if (f == null || t == null) continue;

            float[][][] g = layer.gradientArrays();
            float[][][] w = layer.weightArrays();

            if (g.length != f.length || w.length != f.length) {
                throw new IllegalStateException(
                        "EwcRegularizer: у слоя '" + key + "' ("
                                + layer.getClass().getSimpleName()
                                + ") число массивов изменилось: grad=" + g.length
                                + ", weight=" + w.length + ", fisher=" + f.length);
            }

            for (int i = 0; i < g.length; i++) {
                float[][] gi = g[i];
                float[][] wi = w[i];
                float[][] fi = f[i];
                float[][] ti = t[i];
                for (int r = 0; r < gi.length; r++) {
                    float[] gr = gi[r];
                    float[] wr = wi[r];
                    float[] fr = fi[r];
                    float[] tr = ti[r];
                    for (int c = 0; c < gr.length; c++) {
                        gr[c] += scale * fr[c] * (wr[c] - tr[c]);
                    }
                }
            }
        }
    }

    @Override
    public void save(DataOutputStream out) throws IOException {
        if (fisher == null)
            throw new IOException("EwcGradientRegularizer.save: fisher == null");
        out.writeFloat(lambda);
        fisher.write(out);
    }

    @Override
    public void load(DataInputStream in) throws IOException {
        this.lambda = in.readFloat();
        if (this.lambda < 0f)
            throw new IOException("EwcGradientRegularizer.load: lambda < 0: " + lambda);
        this.fisher = Fisher.read(in);
    }
}