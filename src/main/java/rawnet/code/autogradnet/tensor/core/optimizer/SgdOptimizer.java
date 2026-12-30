package rawnet.code.autogradnet.tensor.core.optimizer;

import rawnet.code.autogradnet.tensor.AutoTensor;
import rawnet.code.autogradnet.tensor.Tensor;

/**
 * SGD (стохастический градиентный спуск) с опциональным momentum.
 *
 * <p>Формула (без momentum): {@code θ -= lr · g}.
 * С momentum: {@code v = μ·v + g}; {@code θ -= lr · v}.
 *
 * <p>Momentum state — {@code IdentityHashMap<AutoTensor, Tensor>} по параметрам
 * (ключ — сам объект). Первый вызов создаёт нулевую скорость.
 */
public class SgdOptimizer implements Optimizer {

    private final float lr;
    private final float momentum;
    private final java.util.IdentityHashMap<AutoTensor, Tensor> velocity = new java.util.IdentityHashMap<>();

    /** SGD без momentum. */
    public SgdOptimizer(float lr) { this(lr, 0f); }

    /** SGD с momentum. */
    public SgdOptimizer(float lr, float momentum) {
        if (lr <= 0f) throw new IllegalArgumentException("lr > 0");
        if (momentum < 0f || momentum >= 1f)
            throw new IllegalArgumentException("momentum in [0, 1)");
        this.lr = lr;
        this.momentum = momentum;
    }

    @Override
    public void step(AutoTensor[] params) {
        for (AutoTensor p : params) {
            if (p.grad() == null) continue;
            int n = p.size();
            int[] idx = new int[p.rank()];
            Tensor g = p.grad();

            if (momentum > 0f) {
                Tensor v = velocity.computeIfAbsent(p, k -> Tensor.zeros(k.shape()));
                for (int f = 0; f < n; f++) {
                    Tensor.unflatten(f, p.shape(), idx);
                    float gv = g.get(idx);
                    float vv = momentum * v.get(idx) + gv;
                    v.set(vv, idx);
                    p.set(p.get(idx) - lr * vv, idx);
                }
            } else {
                // чистый SGD — без аллокации velocity
                for (int f = 0; f < n; f++) {
                    Tensor.unflatten(f, p.shape(), idx);
                    p.set(p.get(idx) - lr * g.get(idx), idx);
                }
            }
        }
    }
}

