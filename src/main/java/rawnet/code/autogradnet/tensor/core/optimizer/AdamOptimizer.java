package rawnet.code.autogradnet.tensor.core.optimizer;

import rawnet.code.autogradnet.tensor.AutoTensor;
import rawnet.code.autogradnet.tensor.Tensor;

import java.util.IdentityHashMap;

/**
 * Adam (Kingma & Ba, 2015) / AdamW (Loshchilov & Hutter, 2019) с
 * decoupled weight decay.
 *
 * <p>Формулы:
 * <pre>
 *   m = β₁·m + (1−β₁)·g
 *   v = β₂·v + (1−β₂)·g²
 *   m̂ = m / (1 − β₁ᵗ)
 *   v̂ = v / (1 − β₂ᵗ)
 *   θ -= lr · (m̂ / (√v̂ + ε) + wd·θ)     // AdamW
 * </pre>
 *
 * <p>Momentum state (m, v) — {@code IdentityHashMap<AutoTensor, Tensor>}
 * по параметрам. {@code t} — глобальный счётчик шагов (начинается с 1,
 * увеличивается на каждом {@code step()}). Bias correction — общий для
 * всех параметров (стандарт).
 */
public class AdamOptimizer implements Optimizer {

    private final float lr;
    private final float beta1;
    private final float beta2;
    private final float eps;
    private final float weightDecay;

    private final IdentityHashMap<AutoTensor, Tensor> m = new IdentityHashMap<>();
    private final IdentityHashMap<AutoTensor, Tensor> v = new IdentityHashMap<>();
    private int t = 0;

    /** Adam с дефолтами (β₁=0.9, β₂=0.999, ε=1e-8, wd=0). */
    public AdamOptimizer(float lr) { this(lr, 0.9f, 0.999f, 1e-8f, 0f); }

    /** AdamW с дефолтами (β₁=0.9, β₂=0.999, ε=1e-8, wd=0.01). */
    public static AdamOptimizer adamW(float lr) {
        return new AdamOptimizer(lr, 0.9f, 0.999f, 1e-8f, 0.01f);
    }

    /** Полный конструктор. */
    public AdamOptimizer(float lr, float beta1, float beta2, float eps, float weightDecay) {
        if (lr <= 0f) throw new IllegalArgumentException("lr > 0");
        if (beta1 < 0f || beta1 >= 1f) throw new IllegalArgumentException("beta1 in [0, 1)");
        if (beta2 < 0f || beta2 >= 1f) throw new IllegalArgumentException("beta2 in [0, 1)");
        if (eps <= 0f) throw new IllegalArgumentException("eps > 0");
        if (weightDecay < 0f) throw new IllegalArgumentException("weightDecay >= 0");
        this.lr = lr;
        this.beta1 = beta1;
        this.beta2 = beta2;
        this.eps = eps;
        this.weightDecay = weightDecay;
    }

    @Override
    public void step(AutoTensor[] params) {
        t++;
        float bc1 = 1f - (float) Math.pow(beta1, t);
        float bc2 = 1f - (float) Math.pow(beta2, t);

        for (AutoTensor p : params) {
            if (p.grad() == null) continue;
            Tensor g = p.grad();
            Tensor mm = m.computeIfAbsent(p, k -> Tensor.zeros(k.shape()));
            Tensor vv = v.computeIfAbsent(p, k -> Tensor.zeros(k.shape()));

            int n = p.size();
            int[] idx = new int[p.rank()];
            for (int f = 0; f < n; f++) {
                Tensor.unflatten(f, p.shape(), idx);
                float gVal = g.get(idx);
                float mVal = beta1 * mm.get(idx) + (1f - beta1) * gVal;
                float vVal = beta2 * vv.get(idx) + (1f - beta2) * gVal * gVal;
                mm.set(mVal, idx);
                vv.set(vVal, idx);
                float mHat = mVal / bc1;
                float vHat = vVal / bc2;
                float update = mHat / ((float) Math.sqrt(vHat) + eps);
                float w = p.get(idx);
                // AdamW: decoupled weight decay
                p.set(w - lr * (update + weightDecay * w), idx);
            }
        }
    }
}
