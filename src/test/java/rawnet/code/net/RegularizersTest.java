package rawnet.code.net;

import org.junit.jupiter.api.Test;
import rawnet.code.dataset.Sample;
import rawnet.code.net.TensorShape;
import rawnet.code.net.core.loss.Mse;
import rawnet.code.net.core.regularizer.L1GradientRegularizer;
import rawnet.code.net.core.regularizer.L2GradientRegularizer;
import rawnet.code.net.core.regularizer.ewc.EwcGradientRegularizer;
import rawnet.code.net.core.regularizer.ewc.Fisher;
import rawnet.code.net.core.regularizer.ewc.FisherInformation;
import rawnet.code.net.layers.core.DenseLayer;
import rawnet.code.net.model.sequence.Sequence;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

class RegularizersTest {

    // ==================== helpers ====================

    /** Dense 2→2 с фиксированными весами/смещениями. */
    private static DenseLayer dense() {
        float[][] w = {{1f, -2f}, {3f, -4f}};
        float[]   b = {0.5f, -0.5f};
        DenseLayer d = (DenseLayer) new DenseLayer.Dto(TensorShape.flat(2))
                .create(TensorShape.flat(2));
        for (int i = 0; i < 2; i++) {
            System.arraycopy(w[i], 0, d.weights[i], 0, 2);
            d.biases[i] = b[i];
        }
        return d;
    }

    private static Sequence model(DenseLayer d) {
        return Sequence.ofLayers(List.of(d));
    }

    // ==================== L1 ====================

    @Test
    void l1_adds_sign_times_scale() {
        DenseLayer d = dense();
        Sequence m = model(d);
        d.zeroGrad();
        d.weightGrad[0][0] = 0.1f; d.weightGrad[0][1] = 0.2f;
        d.weightGrad[1][0] = 0.3f; d.weightGrad[1][1] = 0.4f;
        d.biasGrad[0] = 0.5f;      d.biasGrad[1] = 0.6f;

        new L1GradientRegularizer(0.1f).apply(m, 4);   // scale = 0.4

        assertEquals(0.5f,  d.weightGrad[0][0], 1e-6f);  // 0.1 + 0.4*sign(1)
        assertEquals(-0.2f, d.weightGrad[0][1], 1e-6f);  // 0.2 + 0.4*sign(-2)
        assertEquals(0.7f,  d.weightGrad[1][0], 1e-6f);  // 0.3 + 0.4*sign(3)
        assertEquals(0f,    d.weightGrad[1][1], 1e-6f);  // 0.4 - 0.4*sign(4)
        assertEquals(0.9f,  d.biasGrad[0], 1e-6f);       // 0.5 + 0.4*sign(0.5)
        assertEquals(0.2f,  d.biasGrad[1], 1e-6f);       // 0.6 - 0.4*sign(0.5)
    }

    @Test
    void l1_zero_lambda_noop() {
        DenseLayer d = dense();
        Sequence m = model(d);
        d.zeroGrad();
        d.weightGrad[0][0] = 0.1f;
        new L1GradientRegularizer(0f).apply(m, 4);
        assertEquals(0.1f, d.weightGrad[0][0], 0f);
    }

    @Test
    void l1_save_load() throws Exception {
        L1GradientRegularizer reg = new L1GradientRegularizer(0.42f);
        ByteArrayOutputStream bos = new ByteArrayOutputStream();
        try (DataOutputStream out = new DataOutputStream(bos)) { reg.save(out); }
        L1GradientRegularizer reg2 = new L1GradientRegularizer();
        try (DataInputStream in = new DataInputStream(
                new ByteArrayInputStream(bos.toByteArray()))) { reg2.load(in); }
        assertEquals(0.42f, reg2.lambda(), 0f);
    }

    // ==================== L2 ====================

    @Test
    void l2_adds_weight_times_scale() {
        DenseLayer d = dense();
        Sequence m = model(d);
        d.zeroGrad();

        new L2GradientRegularizer(0.5f).apply(m, 2);   // scale = 1.0

        assertEquals(1f,    d.weightGrad[0][0], 1e-6f);
        assertEquals(-2f,   d.weightGrad[0][1], 1e-6f);
        assertEquals(3f,    d.weightGrad[1][0], 1e-6f);
        assertEquals(-4f,   d.weightGrad[1][1], 1e-6f);
        assertEquals(0.5f,  d.biasGrad[0], 1e-6f);
        assertEquals(-0.5f, d.biasGrad[1], 1e-6f);
    }

    @Test
    void l2_zero_lambda_noop() {
        DenseLayer d = dense();
        Sequence m = model(d);
        d.zeroGrad();
        new L2GradientRegularizer(0f).apply(m, 4);
        for (float[] row : d.weightGrad) for (float v : row) assertEquals(0f, v, 0f);
    }

    @Test
    void l2_save_load() throws Exception {
        L2GradientRegularizer reg = new L2GradientRegularizer(0.3f);
        ByteArrayOutputStream bos = new ByteArrayOutputStream();
        try (DataOutputStream out = new DataOutputStream(bos)) { reg.save(out); }
        L2GradientRegularizer reg2 = new L2GradientRegularizer();
        try (DataInputStream in = new DataInputStream(
                new ByteArrayInputStream(bos.toByteArray()))) { reg2.load(in); }
        assertEquals(0.3f, reg2.lambda(), 0f);
    }

    // ==================== EWC ====================

    /**
     * Fisher под ключом {@code "layer0"} (Sequence → {@code "layer" + 0}):
     * Dense 2→2 — два массива: {@code weightGrad [2][2]} и
     * {@code biasGrad}, обёрнутый в {@code [1][2]}.
     */
    private static Fisher fisherForDense() {
        String key = "layer0";
        float[][][] f = {
                {{1f, 2f}, {3f, 4f}},   // weights
                {{5f, 6f}}               // biases (wrapped [1][2])
        };
        float[][][] t = {
                {{0f, 0f}, {0f, 0f}},   // thetaStar weights
                {{0f, 0f}}               // thetaStar biases
        };
        return new Fisher(Map.of(key, f), Map.of(key, t));
    }

    @Test
    void ewc_adds_quadratic_penalty_grad() {
        DenseLayer d = dense();
        Sequence m = model(d);
        d.zeroGrad();

        new EwcGradientRegularizer(fisherForDense(), 0.5f).apply(m, 4);
        // scale = 0.5 * 4 = 2.0;  grad += 2 * F * (w - θ*)

        assertEquals(2f,   d.weightGrad[0][0], 1e-6f);   // 2*1*(1-0)
        assertEquals(-8f,  d.weightGrad[0][1], 1e-6f);   // 2*2*(-2-0)
        assertEquals(18f,  d.weightGrad[1][0], 1e-6f);   // 2*3*(3-0)
        assertEquals(-32f, d.weightGrad[1][1], 1e-6f);   // 2*4*(-4-0)
        assertEquals(5f,   d.biasGrad[0], 1e-6f);        // 2*5*(0.5-0)
        assertEquals(-6f,  d.biasGrad[1], 1e-6f);        // 2*6*(-0.5-0)
    }

    @Test
    void ewc_zero_lambda_noop() {
        DenseLayer d = dense();
        Sequence m = model(d);
        d.zeroGrad();
        new EwcGradientRegularizer(fisherForDense(), 0f).apply(m, 4);
        for (float[] row : d.weightGrad) for (float v : row) assertEquals(0f, v, 0f);
    }

    @Test
    void ewc_layer_not_in_fisher_skipped() {
        Fisher empty = new Fisher(Map.of(), Map.of());
        DenseLayer d = dense();
        Sequence m = model(d);
        d.zeroGrad();
        d.weightGrad[0][0] = 0.1f;

        new EwcGradientRegularizer(empty, 0.5f).apply(m, 4);

        assertEquals(0.1f, d.weightGrad[0][0], 0f);
    }

    @Test
    void ewc_mismatched_arrays_throws() {
        String key = "layer0";
        // Fisher только с одним массивом (weights), а у Dense их 2
        Fisher fisher = new Fisher(
                Map.of(key, new float[][][]{{{1f, 2f}, {3f, 4f}}}),
                Map.of(key, new float[][][]{{{0f, 0f}, {0f, 0f}}}));
        DenseLayer d = dense();
        Sequence m = model(d);
        d.zeroGrad();

        assertThrows(IllegalStateException.class,
                () -> new EwcGradientRegularizer(fisher, 0.5f).apply(m, 4));
    }

    @Test
    void ewc_save_load() throws Exception {
        EwcGradientRegularizer reg = new EwcGradientRegularizer(fisherForDense(), 0.5f);
        ByteArrayOutputStream bos = new ByteArrayOutputStream();
        try (DataOutputStream out = new DataOutputStream(bos)) { reg.save(out); }

        EwcGradientRegularizer reg2 = new EwcGradientRegularizer();
        try (DataInputStream in = new DataInputStream(
                new ByteArrayInputStream(bos.toByteArray()))) { reg2.load(in); }

        assertEquals(0.5f, reg2.lambda(), 0f);
        assertEquals(1f, reg2.fisher().fisher().get("layer0")[0][0][0], 0f);
        assertEquals(6f, reg2.fisher().fisher().get("layer0")[1][0][1], 0f);
    }

    // ==================== FisherInformation ====================

    @Test
    void fisherInfo_single_sample_MSE() {
        // Dense: 2→2, identity weights, zero biases. x = [1, 0], t = [0.5, 0.5].
        // y = [1, 0]; MSE.derivative → dL/dy = y − t = [0.5, −0.5].
        // dL/dW[i][j] = dL/dy[i] · x[j] → [[0.5, 0], [−0.5, 0]].
        // F = squares → [[0.25, 0], [0.25, 0]].  dL/db = dL/dy; F_b = [0.25, 0.25].
        DenseLayer d = (DenseLayer) new DenseLayer.Dto(TensorShape.flat(2))
                .create(TensorShape.flat(2));
        d.weights[0][0] = 1f; d.weights[0][1] = 0f;
        d.weights[1][0] = 0f; d.weights[1][1] = 1f;
        d.biases[0] = 0f; d.biases[1] = 0f;
        Sequence m = Sequence.ofLayers(List.of(d));

        Sample s = new Sample(new float[]{1f, 0f}, new float[]{0.5f, 0.5f});
        Fisher fisher = FisherInformation.compute(m, List.of(s), new Mse());

        float[][][] f = fisher.fisher().get("layer0");
        assertEquals(0.25f, f[0][0][0], 1e-6f);
        assertEquals(0f,    f[0][0][1], 1e-6f);
        assertEquals(0.25f, f[0][1][0], 1e-6f);
        assertEquals(0f,    f[0][1][1], 1e-6f);
        assertEquals(0.25f, f[1][0][0], 1e-6f);
        assertEquals(0.25f, f[1][0][1], 1e-6f);
    }

    @Test
    void fisherInfo_thetaStar_is_snapshot() {
        DenseLayer d = dense();
        Sequence m = model(d);
        Fisher fisher = FisherInformation.compute(
                m, List.of(new Sample(new float[]{1f, 1f}, new float[]{0f, 0f})), new Mse());

        float origW00 = d.weights[0][0];
        d.weights[0][0] = 999f;   // меняем веса после compute

        float[][][] t = fisher.thetaStar().get("layer0");
        assertEquals(origW00, t[0][0][0], 0f);   // θ* — снимок, не «поплыл»
    }

    @Test
    void fisher_write_read() throws Exception {
        Map<String, float[][][]> f = Map.of(
                "layer0", new float[][][]{{{1f, 2f}, {3f, 4f}}, {{5f, 6f}}});
        Map<String, float[][][]> t = Map.of(
                "layer0", new float[][][]{{{10f, 20f}, {30f, 40f}}, {{50f, 60f}}});
        Fisher fisher = new Fisher(f, t);

        ByteArrayOutputStream bos = new ByteArrayOutputStream();
        try (DataOutputStream out = new DataOutputStream(bos)) { fisher.write(out); }
        Fisher fisher2 = Fisher.read(new DataInputStream(
                new ByteArrayInputStream(bos.toByteArray())));

        float[][][] f2 = fisher2.fisher().get("layer0");
        assertEquals(1f, f2[0][0][0], 0f);
        assertEquals(2f, f2[0][0][1], 0f);
        assertEquals(3f, f2[0][1][0], 0f);
        assertEquals(4f, f2[0][1][1], 0f);
        assertEquals(5f, f2[1][0][0], 0f);
        assertEquals(6f, f2[1][0][1], 0f);

        float[][][] t2 = fisher2.thetaStar().get("layer0");
        assertEquals(10f, t2[0][0][0], 0f);
        assertEquals(60f, t2[1][0][1], 0f);
    }
}