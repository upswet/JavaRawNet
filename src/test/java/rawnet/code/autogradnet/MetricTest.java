package rawnet.code.autogradnet;

import org.junit.jupiter.api.Test;
import rawnet.code.autogradnet.tensor.AutoTensor;
import rawnet.code.autogradnet.tensor.Tensor;
import rawnet.code.autogradnet.tensor.core.loss.Loss;
import rawnet.code.autogradnet.tensor.core.loss.MseLoss;
import rawnet.code.autogradnet.tensor.core.metric.AccuracyMetric;
import rawnet.code.autogradnet.tensor.core.metric.LossMetric;

import static org.junit.jupiter.api.Assertions.*;

class MetricTest {

    @Test
    void accuracy_2d_argmax() {
        // logits: [1,0,0], [0,1,0], [0,0,1] — все правильные
        AutoTensor pred = AutoTensor.of(new float[]{
                1, 0, 0,
                0, 1, 0,
                0, 0, 1
        }, 3, 3);
        Tensor target = Tensor.of(new float[]{
                1, 0, 0,
                0, 1, 0,
                0, 0, 1
        }, 3, 3);

        AccuracyMetric m = new AccuracyMetric();
        m.reset();
        m.update(pred, target);
        assertEquals(1f, m.result(), 1e-6f);
    }

    @Test
    void accuracy_2d_wrong() {
        // logits все → класс 0, target → классы 0,1,2 → 1 из 3 правильных
        AutoTensor pred = AutoTensor.of(new float[]{
                10, 0, 0,
                10, 0, 0,
                10, 0, 0
        }, 3, 3);
        Tensor target = Tensor.of(new float[]{
                1, 0, 0,
                0, 1, 0,
                0, 0, 1
        }, 3, 3);

        AccuracyMetric m = new AccuracyMetric();
        m.reset();
        m.update(pred, target);
        assertEquals(1f / 3f, m.result(), 1e-5f);
    }

    @Test
    void accuracy_1d_threshold() {
        // 1D выход [0.2, 0.8, 0.4, 0.9], target [0, 1, 0, 1], threshold 0.5
        AutoTensor pred = AutoTensor.of(new float[]{0.2f, 0.8f, 0.4f, 0.9f}, 4);
        Tensor target = Tensor.of(new float[]{0, 1, 0, 1}, 4);

        AccuracyMetric m = new AccuracyMetric(0.5f);
        m.reset();
        m.update(pred, target);
        assertEquals(1f, m.result(), 1e-6f);
    }

    @Test
    void accuracy_reset() {
        AutoTensor pred = AutoTensor.of(new float[]{1, 0, 0}, 1, 3);
        Tensor target = Tensor.of(new float[]{1, 0, 0}, 1, 3);
        AccuracyMetric m = new AccuracyMetric();
        m.reset();
        m.update(pred, target);
        assertEquals(1f, m.result(), 0f);
        m.reset();
        assertEquals(0f, m.result(), 0f);
    }

    @Test
    void accuracy_name() {
        assertEquals("Accuracy", new AccuracyMetric().name());
    }

    @Test
    void lossMetric_averages() {
        Loss loss = new MseLoss();
        LossMetric m = new LossMetric(loss);
        m.reset();

        // pred=[1,2], target=[1,2] → MSE = 0
        AutoTensor p1 = AutoTensor.of(new float[]{1, 2}, 2);
        Tensor t1 = Tensor.of(new float[]{1, 2}, 2);
        m.update(p1, t1);

        // pred=[0,0], target=[1,1] → MSE = 1
        AutoTensor p2 = AutoTensor.of(new float[]{0, 0}, 2);
        Tensor t2 = Tensor.of(new float[]{1, 1}, 2);
        m.update(p2, t2);

        // среднее = (0 + 1) / 2 = 0.5
        assertEquals(0.5f, m.result(), 1e-6f);
    }

    @Test
    void lossMetric_reset() {
        LossMetric m = new LossMetric(new MseLoss());
        m.update(AutoTensor.of(new float[]{0, 0}, 2), Tensor.of(new float[]{1, 1}, 2));
        assertEquals(1f, m.result(), 1e-6f);
        m.reset();
        assertEquals(0f, m.result(), 0f);
    }

    @Test
    void lossMetric_name() {
        LossMetric m = new LossMetric(new MseLoss());
        assertEquals("Loss(MseLoss)", m.name());
    }
}