package rawnet.code.autogradnet;

import org.junit.jupiter.api.Test;
import rawnet.code.autogradnet.tensor.AutoTensor;
import rawnet.code.autogradnet.tensor.Tensor;

import java.util.function.Supplier;

import static org.junit.jupiter.api.Assertions.*;

class AutoTensorTest {

    // ==================== gradCheck ====================

    /**
     * Численная проверка градиентов: аналитический (backward) vs численный
     * (центральная разность). Возвращает максимальную относительную ошибку.
     */
    private static float gradCheck(Supplier<AutoTensor> lossFn, AutoTensor... params) {
        float h = 1e-3f;
        float maxErr = 0f;

        // аналитические
        AutoTensor loss = lossFn.get();
        loss.zeroGrad();
        loss.backward();
        float[][] anal = new float[params.length][];
        for (int p = 0; p < params.length; p++) {
            anal[p] = params[p].grad() == null
                    ? new float[params[p].size()]
                    : params[p].grad().contiguous().data.clone();
        }

        // численные
        for (int p = 0; p < params.length; p++) {
            AutoTensor t = params[p];
            int n = t.size();
            int[] shape = t.shape();
            int[] idx = new int[shape.length];
            for (int f = 0; f < n; f++) {
                Tensor.unflatten(f, shape, idx);
                float orig = t.get(idx);

                t.set(orig + h, idx);
                float lp = lossFn.get().get(0);

                t.set(orig - h, idx);
                float lm = lossFn.get().get(0);

                t.set(orig, idx);

                float gNum = (lp - lm) / (2 * h);
                float gAna = anal[p][f];
                float denom = Math.max(Math.max(Math.abs(gNum), Math.abs(gAna)), 1e-8f);
                float err = Math.abs(gNum - gAna) / denom;
                if (err > maxErr) maxErr = err;
            }
        }
        return maxErr;
    }

    // ==================== add / sub ====================

    @Test
    void add_gradCheck() {
        AutoTensor a = AutoTensor.of(new float[]{2f, 3f, 4f}, 3);
        AutoTensor b = AutoTensor.of(new float[]{5f, 6f, 7f}, 3);
        float err = gradCheck(() -> a.add(b).sum(), a, b);
        assertTrue(err < 1e-2f, "err=" + err);
    }

    @Test
    void add_broadcast_gradCheck() {
        AutoTensor a = AutoTensor.of(new float[]{1f, 2f, 3f, 4f, 5f, 6f}, 2, 3);
        AutoTensor b = AutoTensor.of(new float[]{10f, 20f, 30f}, 3);   // broadcast
        float err = gradCheck(() -> a.add(b).sum(), a, b);
        assertTrue(err < 1e-2f, "err=" + err);
    }

    @Test
    void sub_gradCheck() {
        AutoTensor a = AutoTensor.of(new float[]{2f, 3f}, 2);
        AutoTensor b = AutoTensor.of(new float[]{1f, 4f}, 2);
        float err = gradCheck(() -> a.sub(b).sum(), a, b);
        assertTrue(err < 1e-2f, "err=" + err);
    }

    // ==================== mul / div ====================

    @Test
    void mul_gradCheck() {
        AutoTensor a = AutoTensor.of(new float[]{2f, 3f, 4f}, 3);
        AutoTensor b = AutoTensor.of(new float[]{5f, 6f, 7f}, 3);
        float err = gradCheck(() -> a.mul(b).sum(), a, b);
        assertTrue(err < 1e-2f, "err=" + err);
    }

    @Test
    void mul_broadcast_gradCheck() {
        AutoTensor a = AutoTensor.of(new float[]{1f, 2f, 3f, 4f, 5f, 6f}, 2, 3);
        AutoTensor b = AutoTensor.of(new float[]{2f, 3f, 4f}, 3);
        float err = gradCheck(() -> a.mul(b).sum(), a, b);
        assertTrue(err < 1e-2f, "err=" + err);
    }

    @Test
    void div_gradCheck() {
        AutoTensor a = AutoTensor.of(new float[]{2f, 3f, 4f}, 3);
        AutoTensor b = AutoTensor.of(new float[]{1.5f, 2.5f, 3.5f}, 3);
        float err = gradCheck(() -> a.div(b).sum(), a, b);
        assertTrue(err < 1e-2f, "err=" + err);
    }

    // ==================== matmul ====================

    @Test
    void matmul_gradCheck() {
        AutoTensor a = AutoTensor.of(new float[]{1, 2, 3, 4, 5, 6}, 2, 3);
        AutoTensor b = AutoTensor.of(new float[]{1, 2, 3, 4, 5, 6}, 3, 2);
        float err = gradCheck(() -> a.matmul(b).sum(), a, b);
        assertTrue(err < 1e-2f, "err=" + err);
    }

    // ==================== активации ====================

    @Test
    void relu_gradCheck() {
        AutoTensor a = AutoTensor.of(new float[]{-1f, 2f, -3f, 4f}, 4);
        float err = gradCheck(() -> a.relu().sum(), a);
        assertTrue(err < 1e-2f, "err=" + err);
    }

    @Test
    void sigmoid_gradCheck() {
        AutoTensor a = AutoTensor.of(new float[]{-1f, 0.5f, 2f}, 3);
        float err = gradCheck(() -> a.sigmoid().sum(), a);
        assertTrue(err < 1e-2f, "err=" + err);
    }

    @Test
    void tanh_gradCheck() {
        AutoTensor a = AutoTensor.of(new float[]{-0.5f, 0.5f, 1.5f}, 3);
        float err = gradCheck(() -> a.tanh().sum(), a);
        assertTrue(err < 1e-2f, "err=" + err);
    }

    @Test
    void exp_gradCheck() {
        AutoTensor a = AutoTensor.of(new float[]{0f, 1f, 2f}, 3);
        float err = gradCheck(() -> a.exp().sum(), a);
        assertTrue(err < 1e-2f, "err=" + err);
    }

    @Test
    void log_gradCheck() {
        AutoTensor a = AutoTensor.of(new float[]{1f, 2f, 3f}, 3);
        float err = gradCheck(() -> a.log().sum(), a);
        assertTrue(err < 1e-2f, "err=" + err);
    }

    @Test
    void softmax_gradCheck() {
        AutoTensor a = AutoTensor.of(new float[]{1f, 2f, 3f, 4f, 5f, 6f}, 2, 3);
        float err = gradCheck(() -> a.softmax().sum(), a);
        assertTrue(err < 1e-2f, "err=" + err);
    }

    // ==================== цепочки ====================

    @Test
    void chain_linear_then_relu_gradCheck() {
        // y = relu(x @ W + b)
        AutoTensor x = AutoTensor.of(new float[]{1, 2, 3, 4, 5, 6}, 2, 3);
        AutoTensor W = AutoTensor.of(new float[]{0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f}, 3, 2);
        AutoTensor b = AutoTensor.of(new float[]{0.5f, -0.5f}, 2);
        float err = gradCheck(() -> x.matmul(W).add(b).relu().sum(), x, W, b);
        assertTrue(err < 1e-2f, "err=" + err);
    }

    @Test
    void chain_mlp_two_layers_gradCheck() {
        AutoTensor x  = AutoTensor.of(new float[]{1, 2, 3, 4, 5, 6}, 2, 3);
        AutoTensor W1 = AutoTensor.of(new float[]{0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f}, 3, 2);
        AutoTensor b1 = AutoTensor.of(new float[]{0.1f, -0.1f}, 2);
        AutoTensor W2 = AutoTensor.of(new float[]{0.2f, 0.3f, 0.4f, 0.5f}, 2, 2);
        AutoTensor b2 = AutoTensor.of(new float[]{0.05f, -0.05f}, 2);
        float err = gradCheck(() -> {
            AutoTensor h = x.matmul(W1).add(b1).relu();
            return h.matmul(W2).add(b2).sum();
        }, W1, b1, W2, b2);
        assertTrue(err < 1e-2f, "err=" + err);
    }

    // ==================== zeroGrad ====================

    @Test
    void zeroGrad_resets() {
        AutoTensor a = AutoTensor.of(new float[]{1f, 2f}, 2);
        AutoTensor b = AutoTensor.of(new float[]{3f, 4f}, 2);
        AutoTensor loss = a.mul(b).sum();
        loss.backward();
        assertNotNull(a.grad());
        assertEquals(3f, a.grad().get(0), 1e-6f);

        loss.zeroGrad();
        assertEquals(0f, a.grad().get(0), 0f);
        assertEquals(0f, b.grad().get(0), 0f);
    }

    // ==================== shared node (DAG) ====================

    @Test
    void shared_node_grad_accumulates() {
        // y = x * x + x * x = 2*x²
        // dy/dx = 4x
        AutoTensor x = AutoTensor.of(new float[]{2f}, 1);
        AutoTensor loss = x.mul(x).add(x.mul(x)).sum();
        loss.backward();
        assertEquals(8f, x.grad().get(0), 1e-5f);
    }

    // ==================== requiresGrad ====================

    @Test
    void requiresGrad_or_propagates() {
        AutoTensor a = AutoTensor.of(new float[]{1f}, 1).setRequiresGrad(true);
        AutoTensor b = AutoTensor.of(new float[]{2f}, 1).setRequiresGrad(false);
        AutoTensor c = a.add(b);
        assertTrue(c.requiresGrad());
    }

    @Test
    void requiresGrad_false_result() {
        AutoTensor a = AutoTensor.of(new float[]{1f}, 1).setRequiresGrad(false);
        AutoTensor b = AutoTensor.of(new float[]{2f}, 1).setRequiresGrad(false);
        AutoTensor c = a.add(b);
        assertFalse(c.requiresGrad());
    }


    // доп численный тест
    @Test
    void chain_linear_then_relu_gradCheck_verbose() {
        // Та же цепочка, что в chain_linear_then_relu_gradCheck:
        //   y = relu(x @ W + b)
        AutoTensor x = AutoTensor.of(new float[]{1, 2, 3, 4, 5, 6}, 2, 3);
        AutoTensor W = AutoTensor.of(new float[]{0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f}, 3, 2);
        AutoTensor b = AutoTensor.of(new float[]{0.5f, -0.5f}, 2);

        // 1. Аналитический backward
        AutoTensor loss = x.matmul(W).add(b).relu().sum();
        loss.zeroGrad();
        loss.backward();

        System.out.println("=== chain_linear_then_relu_gradCheck_verbose ===");
        System.out.println("loss = " + loss.get(0));

        // Промежуточные z = x@W + b — проверим, что все > 0 (ReLU пропускает)
        AutoTensor z = x.matmul(W).add(b);
        System.out.println("z = " + tensorToString(z));

        // 2. Численная проверка по каждому элементу W, b, x
        float h = 1e-3f;
        float maxErr = 0f;

        // --- W ---
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 2; j++) {
                float orig = W.get(i, j);
                W.set(orig + h, i, j);
                float lp = lossValue(x, W, b);
                W.set(orig - h, i, j);
                float lm = lossValue(x, W, b);
                W.set(orig, i, j);
                float gNum = (lp - lm) / (2 * h);
                float gAna = W.grad().get(i, j);
                float err = relErr(gNum, gAna);
                maxErr = Math.max(maxErr, err);
                System.out.printf("W[%d][%d]: gNum=%+.6f  gAna=%+.6f  err=%.6f%n",
                        i, j, gNum, gAna, err);
            }
        }

        // --- b ---
        for (int j = 0; j < 2; j++) {
            float orig = b.get(j);
            b.set(orig + h, j);
            float lp = lossValue(x, W, b);
            b.set(orig - h, j);
            float lm = lossValue(x, W, b);
            b.set(orig, j);
            float gNum = (lp - lm) / (2 * h);
            float gAna = b.grad().get(j);
            float err = relErr(gNum, gAna);
            maxErr = Math.max(maxErr, err);
            System.out.printf("b[%d]:   gNum=%+.6f  gAna=%+.6f  err=%.6f%n",
                    j, gNum, gAna, err);
        }

        // --- x ---
        for (int i = 0; i < 2; i++) {
            for (int j = 0; j < 3; j++) {
                float orig = x.get(i, j);
                x.set(orig + h, i, j);
                float lp = lossValue(x, W, b);
                x.set(orig - h, i, j);
                float lm = lossValue(x, W, b);
                x.set(orig, i, j);
                float gNum = (lp - lm) / (2 * h);
                float gAna = x.grad().get(i, j);
                float err = relErr(gNum, gAna);
                maxErr = Math.max(maxErr, err);
                System.out.printf("x[%d][%d]: gNum=%+.6f  gAna=%+.6f  err=%.6f%n",
                        i, j, gNum, gAna, err);
            }
        }

        System.out.printf("max relative err = %.6f%n", maxErr);
        // Порог для float32 — 1e-2 (см. обсуждение)
        assertTrue(maxErr < 1e-2f, "maxErr=" + maxErr);
    }

// ==================== helpers ====================

    /** loss = sum(relu(x@W + b)) — пересобирает граф заново. */
    private static float lossValue(AutoTensor x, AutoTensor W, AutoTensor b) {
        return x.matmul(W).add(b).relu().sum().get(0);
    }

    /** Относительная ошибка: |num − ana| / max(|num|, |ana|, eps). */
    private static float relErr(float gNum, float gAna) {
        float denom = Math.max(Math.max(Math.abs(gNum), Math.abs(gAna)), 1e-8f);
        return Math.abs(gNum - gAna) / denom;
    }

    /** Печать тензора 2D (для отладки). */
    private static String tensorToString(Tensor t) {
        int[] shape = t.shape();
        if (shape.length != 2) return t.toString();
        int rows = shape[0], cols = shape[1];
        StringBuilder sb = new StringBuilder("[[");
        for (int i = 0; i < rows; i++) {
            if (i > 0) sb.append("], [");
            for (int j = 0; j < cols; j++) {
                if (j > 0) sb.append(", ");
                sb.append(String.format("%+.4f", t.get(i, j)));
            }
        }
        sb.append("]]");
        return sb.toString();
    }

    // ==================== фабрики генерации ====================

    @Test
    void zeros_creates_zero_tensor() {
        AutoTensor t = AutoTensor.zeros(2, 3);
        assertEquals(2, t.rank());
        assertEquals(6, t.size());
        for (int i = 0; i < 2; i++)
            for (int j = 0; j < 3; j++)
                assertEquals(0f, t.get(i, j), 0f);
        assertTrue(t.requiresGrad());   // по умолчанию — обучаемый
    }

    @Test
    void ones_creates_unit_tensor() {
        AutoTensor t = AutoTensor.ones(2, 2);
        for (int i = 0; i < 2; i++)
            for (int j = 0; j < 2; j++)
                assertEquals(1f, t.get(i, j), 0f);
    }

    @Test
    void randn_has_approximate_std() {
        // N(0, 0.1²) на 10000 элементов — std ≈ 0.1
        AutoTensor t = AutoTensor.randn(new java.util.Random(42), 0.1f, 10000);
        double sum = 0, sumSq = 0;
        for (float v : t.data) { sum += v; sumSq += v * v; }
        double mean = sum / 10000;
        double std = Math.sqrt(sumSq / 10000 - mean * mean);
        assertEquals(0.0, mean, 0.02);       // среднее ≈ 0
        assertEquals(0.1, std, 0.02);         // std ≈ 0.1
    }

    @Test
    void uniform_in_range() {
        AutoTensor t = AutoTensor.uniform(new java.util.Random(42), -2f, 3f, 1000);
        for (float v : t.data) {
            assertTrue(v >= -2f && v <= 3f, "v=" + v);
        }
    }

    @Test
    void xavier_range() {
        // [2, 2]: fanIn=2, fanOut=2 → limit = sqrt(6/4) = 1.2247
        AutoTensor W = AutoTensor.xavier(new java.util.Random(42), 2, 2);
        float limit = (float) Math.sqrt(6.0 / 4);
        for (float v : W.data) {
            assertTrue(Math.abs(v) <= limit + 1e-6f, "v=" + v + " limit=" + limit);
        }
        assertTrue(W.requiresGrad());
    }

    @Test
    void kaiming_std() {
        // [2, 2]: fanIn = size / out = 4/2 = 2 → std = sqrt(2/2) = 1.0
        AutoTensor W = AutoTensor.kaiming(new java.util.Random(42), 2, 2);
        double sumSq = 0;
        for (float v : W.data) sumSq += v * v;
        double std = Math.sqrt(sumSq / W.size());
        assertEquals(1.0, std, 0.3);   // грубо — на 4 элементах
    }

    @Test
    void xavier_reproducible_with_seed() {
        AutoTensor a = AutoTensor.xavier(new java.util.Random(42), 3, 4);
        AutoTensor b = AutoTensor.xavier(new java.util.Random(42), 3, 4);
        for (int i = 0; i < a.size(); i++) assertEquals(a.data[i], b.data[i], 0f);
    }
}