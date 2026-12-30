package rawnet.code.autogradnet;

import org.junit.jupiter.api.Test;
import rawnet.code.autogradnet.tensor.AutoTensor;
import rawnet.code.autogradnet.tensor.Tensor;
import rawnet.code.autogradnet.tensor.core.optimizer.AdamOptimizer;
import rawnet.code.autogradnet.tensor.core.optimizer.SgdOptimizer;

import static org.junit.jupiter.api.Assertions.*;

class OptimizerTest {

    /** Удобный хелпер: установить grad = скаляр (на 1-элементном тензоре). */
    private static void setGradScalar(AutoTensor p, float v) {
        p.setGradForTest(Tensor.of(new float[]{v}, 1));
    }

    // ==================== SGD ====================

    @Test
    void sgd_no_momentum_updates_weights() {
        // θ=1, g=0.5, lr=0.1 → θ' = 1 − 0.1·0.5 = 0.95
        AutoTensor p = AutoTensor.of(new float[]{1f}, 1);
        setGradScalar(p, 0.5f);
        new SgdOptimizer(0.1f).step(new AutoTensor[]{p});
        assertEquals(0.95f, p.get(0), 1e-6f);
    }

    @Test
    void sgd_with_momentum_accumulates_velocity() {
        // θ=1, g=0.5, lr=0.1, momentum=0.9
        // v1 = 0.9·0 + 0.5 = 0.5   → θ'  = 1   − 0.1·0.5  = 0.95
        // v2 = 0.9·0.5 + 0.5 = 0.95 → θ'' = 0.95 − 0.1·0.95 = 0.855
        AutoTensor p = AutoTensor.of(new float[]{1f}, 1);
        SgdOptimizer opt = new SgdOptimizer(0.1f, 0.9f);

        setGradScalar(p, 0.5f);
        opt.step(new AutoTensor[]{p});
        assertEquals(0.95f, p.get(0), 1e-5f);

        setGradScalar(p, 0.5f);   // перезаписывает grad, velocity — сохраняется
        opt.step(new AutoTensor[]{p});
        assertEquals(0.855f, p.get(0), 1e-5f);
    }

    // ==================== Adam ====================

    @Test
    void adam_first_step() {
        // Первый шаг: m̂ = g, v̂ = g² → update ≈ sign(g) = 1
        // θ=1, lr=0.1 → θ' ≈ 1 − 0.1·(0.5/(0.5+eps)) ≈ 0.9
        AutoTensor p = AutoTensor.of(new float[]{1f}, 1);
        setGradScalar(p, 0.5f);
        new AdamOptimizer(0.1f).step(new AutoTensor[]{p});
        assertEquals(0.9f, p.get(0), 1e-3f);
    }

    @Test
    void adam_bias_correction() {
        // После 2 шагов: m̂, v̂ — с bias correction. Параметр уменьшается.
        AutoTensor p = AutoTensor.of(new float[]{1f}, 1);
        AdamOptimizer opt = new AdamOptimizer(0.1f);

        setGradScalar(p, 0.5f);
        opt.step(new AutoTensor[]{p});
        float after1 = p.get(0);

        setGradScalar(p, 0.5f);
        opt.step(new AutoTensor[]{p});
        float after2 = p.get(0);

        assertTrue(after1 < 1f, "after1=" + after1);
        assertTrue(after2 < after1, "after2=" + after2);
    }

    @Test
    void adam_zero_grad_no_change() {
        // g=0 → update=0 → θ не меняется
        AutoTensor p = AutoTensor.of(new float[]{1f}, 1);
        setGradScalar(p, 0f);
        new AdamOptimizer(0.1f).step(new AutoTensor[]{p});
        assertEquals(1f, p.get(0), 1e-6f);
    }

    @Test
    void adam_grad_null_skipped() {
        // grad == null → параметр не трогается
        AutoTensor p = AutoTensor.of(new float[]{1f}, 1);
        // grad не задаём (null)
        new AdamOptimizer(0.1f).step(new AutoTensor[]{p});
        assertEquals(1f, p.get(0), 0f);
    }
}