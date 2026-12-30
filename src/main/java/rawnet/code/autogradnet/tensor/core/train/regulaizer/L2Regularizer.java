package rawnet.code.autogradnet.tensor.core.train.regulaizer;

import rawnet.code.autogradnet.tensor.AutoTensor;
import rawnet.code.autogradnet.tensor.Tensor;

/** L2: {@code L = (λ/2)·Σθ²}. Градиент: {@code g += λ·θ}. */
public class L2Regularizer implements GradientRegularizer {

    private final float lambda;

    public L2Regularizer(float lambda) {
        if (lambda < 0f) throw new IllegalArgumentException("lambda >= 0");
        this.lambda = lambda;
    }

    @Override
    public void apply(AutoTensor[] params, int batchSize) {
        if (lambda == 0f) return;
        float scale = lambda * batchSize;   // как в Layer-версии
        for (AutoTensor p : params) {
            Tensor g = p.grad();
            if (g == null) continue;
            int n = p.size();
            int[] idx = new int[p.rank()];
            for (int f = 0; f < n; f++) {
                Tensor.unflatten(f, p.shape(), idx);
                g.set(g.get(idx) + scale * p.get(idx), idx);
            }
        }
    }
}