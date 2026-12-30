package rawnet.code.autogradnet;

import org.junit.jupiter.api.Test;
import rawnet.code.autogradnet.tensor.AutoTensor;
import rawnet.code.autogradnet.tensor.Tensor;
import rawnet.code.autogradnet.tensor.core.loss.BceLoss;
import rawnet.code.autogradnet.tensor.core.loss.CrossEntropyLoss;
import rawnet.code.autogradnet.tensor.core.loss.MseLoss;

import static org.junit.jupiter.api.Assertions.*;

class LossTest {

    // ==================== MSE ====================

    @Test
    void mse_zero_when_equal() {
        AutoTensor p = AutoTensor.of(new float[]{1, 2, 3}, 3);
        Tensor t = Tensor.of(new float[]{1, 2, 3}, 3);
        assertEquals(0f, new MseLoss().loss(p, t).get(0), 1e-6f);
    }

    @Test
    void mse_value() {
        // pred=[0,0,0], target=[1,1,1] → mean([1,1,1]) = 1
        AutoTensor p = AutoTensor.of(new float[]{0, 0, 0}, 3);
        Tensor t = Tensor.of(new float[]{1, 1, 1}, 3);
        assertEquals(1f, new MseLoss().loss(p, t).get(0), 1e-6f);
    }

    @Test
    void mse_grad() {
        // L = mean((p−t)²) → dL/dp = 2(p−t)/n
        AutoTensor p = AutoTensor.of(new float[]{0, 0}, 2);
        Tensor t = Tensor.of(new float[]{1, 2}, 2);
        AutoTensor loss = new MseLoss().loss(p, t);
        assertEquals(2.5f, loss.get(0), 1e-6f);
        loss.zeroGrad();
        loss.backward();
        assertEquals(-1f, p.grad().get(0), 1e-6f);   // 2*(0-1)/2 = -1
        assertEquals(-2f, p.grad().get(1), 1e-6f);   // 2*(0-2)/2 = -2
    }

    // ==================== CrossEntropy ====================

    @Test
    void ce_uniform_logits() {
        // logits=[0,0,0], target=[1,0,0] → −log(1/3) = log(3)
        AutoTensor logits = AutoTensor.of(new float[]{0, 0, 0}, 1, 3);
        Tensor target = Tensor.of(new float[]{1, 0, 0}, 1, 3);
        AutoTensor loss = new CrossEntropyLoss().loss(logits, target);
        assertEquals((float) Math.log(3), loss.get(0), 1e-5f);
    }

    @Test
    void ce_confident_correct() {
        // logits=[10,0,0], target=[1,0,0] → loss ≈ 0 (уверен и прав)
        AutoTensor logits = AutoTensor.of(new float[]{10, 0, 0}, 1, 3);
        Tensor target = Tensor.of(new float[]{1, 0, 0}, 1, 3);
        AutoTensor loss = new CrossEntropyLoss().loss(logits, target);
        assertTrue(loss.get(0) < 1e-3f, "loss=" + loss.get(0));
    }

    @Test
    void ce_confident_wrong() {
        // logits=[10,0,0], target=[0,1,0] → loss ≈ 10
        AutoTensor logits = AutoTensor.of(new float[]{10, 0, 0}, 1, 3);
        Tensor target = Tensor.of(new float[]{0, 1, 0}, 1, 3);
        AutoTensor loss = new CrossEntropyLoss().loss(logits, target);
        assertTrue(loss.get(0) > 9f, "loss=" + loss.get(0));
    }

    @Test
    void ce_accepts_index_target() {
        // target — индексы [1] (класс 1), эквивалентно one-hot [0,1,0]
        AutoTensor logits = AutoTensor.of(new float[]{0, 0, 0}, 1, 3);
        Tensor idxTarget = Tensor.of(new float[]{1}, 1);
        Tensor onehotTarget = Tensor.of(new float[]{0, 1, 0}, 1, 3);
        AutoTensor l1 = new CrossEntropyLoss().loss(logits, idxTarget);
        AutoTensor l2 = new CrossEntropyLoss().loss(logits, onehotTarget);
        assertEquals(l1.get(0), l2.get(0), 1e-6f);
    }

    // ==================== BCE ====================

    @Test
    void bce_at_zero_logit() {
        // z=0, t=0.5 → −log(σ(0)) = log(2) ≈ 0.6931
        AutoTensor z = AutoTensor.of(new float[]{0f}, 1);
        Tensor t = Tensor.of(new float[]{0.5f}, 1);
        AutoTensor loss = new BceLoss().loss(z, t);
        assertEquals((float) Math.log(2), loss.get(0), 1e-5f);
    }

    @Test
    void bce_confident_correct() {
        // z=10, t=1 → loss ≈ 0
        AutoTensor z = AutoTensor.of(new float[]{10f}, 1);
        Tensor t = Tensor.of(new float[]{1f}, 1);
        AutoTensor loss = new BceLoss().loss(z, t);
        assertTrue(loss.get(0) < 1e-3f, "loss=" + loss.get(0));
    }

    @Test
    void bce_confident_wrong() {
        // z=10, t=0 → loss ≈ 10
        AutoTensor z = AutoTensor.of(new float[]{10f}, 1);
        Tensor t = Tensor.of(new float[]{0f}, 1);
        AutoTensor loss = new BceLoss().loss(z, t);
        assertTrue(loss.get(0) > 9f, "loss=" + loss.get(0));
    }

    @Test
    void bce_numerically_stable_large_negative() {
        // z = -100, t = 1 → BCE "хотел бы" ≈ 100, но exp(100) = inf в float32.
        // BceLoss делает clamp logits до [-20, 20]: z = -100 → -20.
        // softplus(20) ≈ 20 → loss ≈ 20 (не inf, не NaN).
        AutoTensor z = AutoTensor.of(new float[]{-100f}, 1);
        Tensor t = Tensor.of(new float[]{1f}, 1);
        AutoTensor loss = new BceLoss().loss(z, t);
        float l = loss.get(0);

        // Численная устойчивость: не NaN, не Inf.
        assertFalse(Float.isNaN(l), "loss NaN");
        assertFalse(Float.isInfinite(l), "loss inf");

        // После clamp z=-100 → -20 → loss ≈ softplus(20) ≈ 20.
        assertTrue(l > 15f && l < 25f, "loss=" + l);
    }
}