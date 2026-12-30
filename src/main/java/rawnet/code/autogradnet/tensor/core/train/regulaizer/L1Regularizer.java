package rawnet.code.autogradnet.tensor.core.train.regulaizer;

import rawnet.code.autogradnet.tensor.AutoTensor;
import rawnet.code.autogradnet.tensor.Tensor;

/**
 * L1-регуляризатор: {@code L = λ·Σ|θ|}. Градиент: {@code g += λ·sign(θ)}.
 */
public class L1Regularizer implements GradientRegularizer {

    private final float lambda;

    public L1Regularizer(float lambda) {
        if (lambda < 0f) throw new IllegalArgumentException("lambda >= 0");
        this.lambda = lambda;
    }

    @Override
    public void apply(AutoTensor[] params, int batchSize) {
        if (lambda == 0f) return;
        float scale = lambda * batchSize;
        for (AutoTensor p : params) {
            Tensor g = p.grad();
            if (g == null) continue;
            int n = p.size();
            int[] idx = new int[p.rank()];
            for (int f = 0; f < n; f++) {
                Tensor.unflatten(f, p.shape(), idx);
                float w = p.get(idx);
                if (w > 0f)      g.set(g.get(idx) + scale, idx);
                else if (w < 0f) g.set(g.get(idx) - scale, idx);
                // w == 0 → sign(0) = 0 → не трогаем
            }
        }
    }
}