package rawnet.code.autogradnet;

import org.junit.jupiter.api.Test;
import rawnet.code.autogradnet.tensor.AutoTensor;
import rawnet.code.autogradnet.tensor.Tensor;
import rawnet.code.autogradnet.tensor.core.loss.MseLoss;
import rawnet.code.autogradnet.tensor.core.optimizer.AdamOptimizer;
import rawnet.code.autogradnet.tensor.core.optimizer.SgdOptimizer;
import rawnet.code.autogradnet.tensor.core.train.Trainer;
import rawnet.code.autogradnet.tensor.core.train.regulaizer.GradientRegularizer;
import rawnet.code.autogradnet.tensor.core.train.regulaizer.L1Regularizer;
import rawnet.code.autogradnet.tensor.core.train.regulaizer.L2Regularizer;
import rawnet.code.dataset.Sample;

import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

class RegularizerTest {

    // ==================== helpers ====================

    /**
     * Один шаг обучения с регуляризатором.
     *
     * <p>Модель: {@code y = x @ w}, где {@code x: [1, 1]}, {@code w: [1, 1]}
     * (2D — чтобы {@code matmul} работал). Вход {@code x = 1}, target = 0.
     * {@code loss = (y − 0)² = w²}. {@code dL/dw = 2·w·x = 2·w}.
     *
     * @param reg регуляризатор (или {@code null})
     * @return параметр {@code w} после шага
     */
    private static AutoTensor runOneStep(GradientRegularizer reg) {
        AutoTensor w = AutoTensor.of(new float[]{1f}, 1, 1);   // 2D [1, 1]
        Sample s = new Sample(new float[]{1f}, new float[]{0f});

        Trainer trainer = new Trainer(
                (x, p) -> x.matmul(p[0]),   // y = x @ w   [1,1] @ [1,1] = [1,1]
                new MseLoss(),
                new SgdOptimizer(0.1f),
                new AutoTensor[]{w},
                List.of(s), List.of(),
                List.of(),
                1, 1
        );
        if (reg != null) trainer.addRegularizer(reg);

        trainer.train();
        return w;
    }

    // ==================== L2Regularizer ====================

    @Test
    void l2_zero_lambda_noop() {
        AutoTensor w = runOneStep(new L2Regularizer(0f));
        // grad = 2·w = 2, step: w -= 0.1·2 = 0.8
        assertEquals(0.8f, w.get(0, 0), 1e-5f);
    }

    @Test
    void l2_adds_lambda_times_weight() {
        // w=1, grad_loss=2, L2: g += 1·1·1 = 1 → g=3.
        // scale(1/1) — no-op. step: w -= 0.1·3 = 0.7.
        AutoTensor w = runOneStep(new L2Regularizer(1f));
        assertEquals(0.7f, w.get(0, 0), 1e-5f);
    }

    @Test
    void l2_scale_independent_of_batch() {
        // 2 примера: loss-градиент = 4, L2: g += 2·1·1 = 2 → g=6.
        // scale(1/2): g=3. step: w -= 0.1·3 = 0.7.
        AutoTensor w = AutoTensor.of(new float[]{1f}, 1, 1);
        List<Sample> samples = List.of(
                new Sample(new float[]{1f}, new float[]{0f}),
                new Sample(new float[]{1f}, new float[]{0f})
        );

        Trainer trainer = new Trainer(
                (x, p) -> x.matmul(p[0]),
                new MseLoss(),
                new SgdOptimizer(0.1f),
                new AutoTensor[]{w},
                samples, List.of(),
                List.of(),
                2, 1
        ).addRegularizer(new L2Regularizer(1f));

        trainer.train();
        assertEquals(0.7f, w.get(0, 0), 1e-5f);
    }

    // ==================== L1Regularizer ====================

    @Test
    void l1_zero_lambda_noop() {
        AutoTensor w = runOneStep(new L1Regularizer(0f));
        assertEquals(0.8f, w.get(0, 0), 1e-5f);
    }

    @Test
    void l1_positive_weight() {
        // w=1 > 0 → sign=+1 → g += 1. g = 2+1 = 3. step: w -= 0.1·3 = 0.7.
        AutoTensor w = runOneStep(new L1Regularizer(1f));
        assertEquals(0.7f, w.get(0, 0), 1e-5f);
    }

    @Test
    void l1_negative_weight() {
        // w=-1 < 0 → sign=-1 → g += -1. grad_loss = 2·w = -2.
        // g = -2 - 1 = -3. step: w -= 0.1·(-3) = -1 + 0.3 = -0.7.
        AutoTensor w = AutoTensor.of(new float[]{-1f}, 1, 1);
        Sample s = new Sample(new float[]{1f}, new float[]{0f});

        Trainer trainer = new Trainer(
                (x, p) -> x.matmul(p[0]),
                new MseLoss(),
                new SgdOptimizer(0.1f),
                new AutoTensor[]{w},
                List.of(s), List.of(),
                List.of(),
                1, 1
        ).addRegularizer(new L1Regularizer(1f));

        trainer.train();
        assertEquals(-0.7f, w.get(0, 0), 1e-5f);
    }

    // ==================== Несколько регуляризаторов ====================

    @Test
    void multiple_regularizers_applied_in_order() {
        // w=1, grad_loss=2. L2(λ=1): g=3. L1(λ=1): g=4.
        // step: w -= 0.1·4 = 0.6.
        AutoTensor w = AutoTensor.of(new float[]{1f}, 1, 1);
        Sample s = new Sample(new float[]{1f}, new float[]{0f});

        Trainer trainer = new Trainer(
                (x, p) -> x.matmul(p[0]),
                new MseLoss(),
                new SgdOptimizer(0.1f),
                new AutoTensor[]{w},
                List.of(s), List.of(),
                List.of(),
                1, 1
        ).addRegularizer(new L2Regularizer(1f))
                .addRegularizer(new L1Regularizer(1f));

        trainer.train();
        assertEquals(0.6f, w.get(0, 0), 1e-5f);
    }

    @Test
    void regularizer_null_in_grad_skipped() {
        AutoTensor w = runOneStep(new L2Regularizer(1f));
        assertNotNull(w.grad());
    }

    // ==================== Порядок: regularizer ДО scaleParamGrad ====================

    @Test
    void regularizer_before_scale() {
        AutoTensor w = AutoTensor.of(new float[]{1f}, 1, 1);
        List<Sample> samples = List.of(
                new Sample(new float[]{1f}, new float[]{0f}),
                new Sample(new float[]{1f}, new float[]{0f})
        );

        Trainer trainer = new Trainer(
                (x, p) -> x.matmul(p[0]),
                new MseLoss(),
                new SgdOptimizer(0.1f),
                new AutoTensor[]{w},
                samples, List.of(),
                List.of(),
                2, 1
        ).addRegularizer(new L2Regularizer(1f));

        trainer.train();
        assertEquals(0.7f, w.get(0, 0), 1e-5f);
    }

    // ==================== Интеграция с XOR ====================

    @Test
    void xor_with_l2_still_trains() {
        List<Sample> xor = List.of(
                new Sample(new float[]{0, 0}, new float[]{0}),
                new Sample(new float[]{0, 1}, new float[]{1}),
                new Sample(new float[]{1, 0}, new float[]{1}),
                new Sample(new float[]{1, 1}, new float[]{0})
        );

        AutoTensor W1 = AutoTensor.kaiming(new java.util.Random(42), 2, 4);
        AutoTensor b1 = AutoTensor.zeros(4);
        AutoTensor W2 = AutoTensor.kaiming(new java.util.Random(42), 4, 4);
        AutoTensor b2 = AutoTensor.zeros(4);
        AutoTensor W3 = AutoTensor.kaiming(new java.util.Random(42), 4, 1);
        AutoTensor b3 = AutoTensor.zeros(1);
        AutoTensor[] params = {W1, b1, W2, b2, W3, b3};

        Trainer.ForwardFn forward = (x, p) -> {
            AutoTensor h1 = x.matmul(p[0]).add(p[1]).relu();
            AutoTensor h2 = h1.matmul(p[2]).add(p[3]).relu();
            return h2.matmul(p[4]).add(p[5]).sigmoid();
        };

        Trainer trainer = new Trainer(
                forward, new MseLoss(), new AdamOptimizer(0.01f),
                params, xor, xor,
                List.of(),
                4, 1000
        ).addRegularizer(new L2Regularizer(1e-4f));   // маленький λ

        trainer.train();

        float[][] inputs = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};
        float[] expected = {0, 1, 1, 0};
        for (int i = 0; i < 4; i++) {
            AutoTensor x = AutoTensor.of(inputs[i], false, 1, 2);
            float y = forward.forward(x, params).get(0, 0);
            if (expected[i] == 1) assertTrue(y > 0.5f, "i=" + i + " p=" + y);
            else                  assertTrue(y < 0.5f, "i=" + i + " p=" + y);
        }
    }
}