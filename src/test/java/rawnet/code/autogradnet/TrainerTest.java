package rawnet.code.autogradnet;

import org.junit.jupiter.api.Test;
import rawnet.code.autogradnet.tensor.AutoTensor;
import rawnet.code.autogradnet.tensor.core.loss.BceLoss;
import rawnet.code.autogradnet.tensor.core.loss.MseLoss;
import rawnet.code.autogradnet.tensor.core.metric.AccuracyMetric;
import rawnet.code.autogradnet.tensor.core.metric.LossMetric;
import rawnet.code.autogradnet.tensor.core.metric.Metric;
import rawnet.code.autogradnet.tensor.core.optimizer.AdamOptimizer;
import rawnet.code.autogradnet.tensor.core.train.callback.EarlyStopping;
import rawnet.code.autogradnet.tensor.core.train.Trainer;
import rawnet.code.autogradnet.tensor.core.train.callback.TrainerCallback;
import rawnet.code.dataset.Sample;

import java.util.List;
import java.util.concurrent.atomic.AtomicInteger;

import static org.junit.jupiter.api.Assertions.*;

class TrainerTest {

    // ==================== XOR ====================

    @Test
    void xor_trains() {
        List<Sample> xor = List.of(
                new Sample(new float[]{0, 0}, new float[]{0}),
                new Sample(new float[]{0, 1}, new float[]{1}),
                new Sample(new float[]{1, 0}, new float[]{1}),
                new Sample(new float[]{1, 1}, new float[]{0})
        );

        // 2 → 4 → 4 → 1 (два скрытых слоя — больше ёмкости для XOR)
        AutoTensor W1 = AutoTensor.kaiming(new java.util.Random(42), 2, 4);   // [in=2, out=4]
        AutoTensor b1 = AutoTensor.zeros(4);
        AutoTensor W2 = AutoTensor.kaiming(new java.util.Random(42), 4, 4);   // [in=4, out=4]
        AutoTensor b2 = AutoTensor.zeros(4);
        AutoTensor W3 = AutoTensor.kaiming(new java.util.Random(42), 4, 1);   // [in=4, out=1]
        AutoTensor b3 = AutoTensor.zeros(1);
        AutoTensor[] params = {W1, b1, W2, b2, W3, b3};

        // forward: sigmoid на выходе (MseLoss работает с вероятностями)
        Trainer.ForwardFn forward = (x, p) -> {
            AutoTensor h1 = x.matmul(p[0]).add(p[1]).relu();
            AutoTensor h2 = h1.matmul(p[2]).add(p[3]).relu();
            return h2.matmul(p[4]).add(p[5]).sigmoid();
        };

        float[][] inputs = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};
        float[] expected = {0, 1, 1, 0};

        // ===== ДО обучения =====
        System.out.println("=== BEFORE training ===");
        printPredictions(forward, params, inputs, expected);

        // ===== Обучаем =====
        Trainer trainer = new Trainer(
                forward, new MseLoss(), new AdamOptimizer(0.01f),
                params, xor, xor,
                List.of(new LossMetric(new MseLoss())),
                4, 2000
        );

        // Callback для дебага: каждые 200 эпох — вывод y
        trainer.addCallback(new TrainerCallback() {
            @Override
            public boolean onEpochEnd(Trainer t, int epoch, List<Metric> metrics) {
                if (epoch % 200 == 0 || epoch == 1999) {
                    System.out.println("--- after epoch " + epoch + " ---");
                    printPredictions(forward, params, inputs, expected);
                }
                return false;
            }
        });

        trainer.train();

        // ===== ПОСЛЕ обучения =====
        System.out.println("=== AFTER training ===");
        printPredictions(forward, params, inputs, expected);

        // ===== Проверка XOR =====
        for (int i = 0; i < 4; i++) {
            AutoTensor x = AutoTensor.of(inputs[i], false, 1, 2);
            float y = forward.forward(x, params).get(0, 0);   // sigmoid уже в forward
            if (expected[i] == 1) assertTrue(y > 0.5f, "i=" + i + " p=" + y);
            else                  assertTrue(y < 0.5f, "i=" + i + " p=" + y);
        }
    }

    /** Печать предсказаний для всех 4 входов XOR. */
    private static void printPredictions(Trainer.ForwardFn forward, AutoTensor[] params,
                                         float[][] inputs, float[] expected) {
        for (int i = 0; i < 4; i++) {
            AutoTensor x = AutoTensor.of(inputs[i], false, 1, 2);
            float y = forward.forward(x, params).get(0, 0);
            System.out.printf("  in=%s  y=%.4f  expected=%.0f%n",
                    java.util.Arrays.toString(inputs[i]), y, expected[i]);
        }
    }


    private static void zeroParams(AutoTensor[] params) {
        for (AutoTensor p : params) {
            if (p.grad() != null) {
                java.util.Arrays.fill(p.grad().data, 0f);
            }
        }
    }

    @Test
    void early_stopping_stops_before_max_epoch() {
        List<Sample> xor = List.of(
                new Sample(new float[]{0, 0}, new float[]{0}),
                new Sample(new float[]{0, 1}, new float[]{1}),
                new Sample(new float[]{1, 0}, new float[]{1}),
                new Sample(new float[]{1, 1}, new float[]{0})
        );

        AutoTensor W1 = AutoTensor.xavier(new java.util.Random(42), 2, 2);   // [in=2, out=2]
        AutoTensor b1 = AutoTensor.zeros(2);
        AutoTensor W2 = AutoTensor.xavier(new java.util.Random(42), 2, 1);   // [in=2, out=1] — ИСПРАВЛЕНО
        AutoTensor b2 = AutoTensor.zeros(1);
        AutoTensor[] params = {W1, b1, W2, b2};

        Trainer.ForwardFn forward = (x, p) -> {
            AutoTensor h = x.matmul(p[0]).add(p[1]).relu();
            return h.matmul(p[2]).add(p[3]);
        };

        AtomicInteger epochs = new AtomicInteger(0);
        Trainer trainer = new Trainer(
                forward, new BceLoss(), new AdamOptimizer(0.01f),
                params, xor, xor,
                List.of(new AccuracyMetric(0f)),
                4, 500
        ).addCallback(new EarlyStopping(20, 0.01f));

        // Считаем эпохи через callback
        trainer.addCallback(new TrainerCallback() {
            @Override
            public boolean onEpochEnd(Trainer t, int epoch, List<Metric> metrics) {
                epochs.incrementAndGet();
                return false;
            }
        });

        trainer.train();

        // early stop сработал — эпох меньше 500
        assertTrue(epochs.get() < 500, "epochs=" + epochs.get());
    }

    @Test
    void callback_can_stop_after_batch() {
        List<Sample> xor = List.of(
                new Sample(new float[]{0, 0}, new float[]{0}),
                new Sample(new float[]{0, 1}, new float[]{1})
        );

        AutoTensor W1 = AutoTensor.xavier(new java.util.Random(42), 2, 2);   // [in=2, out=2]
        AutoTensor b1 = AutoTensor.zeros(2);
        AutoTensor W2 = AutoTensor.xavier(new java.util.Random(42), 2, 1);   // [in=2, out=1] — ИСПРАВЛЕНО
        AutoTensor b2 = AutoTensor.zeros(1);
        AutoTensor[] params = {W1, b1, W2, b2};

        Trainer.ForwardFn forward = (x, p) -> {
            AutoTensor h = x.matmul(p[0]).add(p[1]).relu();
            return h.matmul(p[2]).add(p[3]);
        };

        AtomicInteger batchCount = new AtomicInteger(0);
        Trainer trainer = new Trainer(
                forward, new BceLoss(), new AdamOptimizer(0.01f),
                params, xor, xor,
                List.of(new AccuracyMetric(0f)),
                2, 100
        ).addCallback(new TrainerCallback() {
            @Override
            public boolean onBatchEnd(Trainer t, int epoch, int batch, AutoTensor[] ps) {
                // остановка на 1-м батче 1-й эпохи
                return batchCount.incrementAndGet() >= 1;
            }
        });

        trainer.train();

        assertEquals(1, batchCount.get(), "остановка на 1-м батче");
    }

    @Test
    void callback_order_is_preserved() {
        List<Sample> xor = List.of(
                new Sample(new float[]{0, 0}, new float[]{0})
        );

        AutoTensor W1 = AutoTensor.xavier(new java.util.Random(42), 2, 2);   // [in=2, out=2]
        AutoTensor b1 = AutoTensor.zeros(2);
        AutoTensor W2 = AutoTensor.xavier(new java.util.Random(42), 2, 1);   // [in=2, out=1] — ИСПРАВЛЕНО
        AutoTensor b2 = AutoTensor.zeros(1);
        AutoTensor[] params = {W1, b1, W2, b2};

        Trainer.ForwardFn forward = (x, p) -> {
            AutoTensor h = x.matmul(p[0]).add(p[1]).relu();
            return h.matmul(p[2]).add(p[3]);
        };

        StringBuilder order = new StringBuilder();
        Trainer trainer = new Trainer(
                forward, new BceLoss(), new AdamOptimizer(0.01f),
                params, xor, xor,
                List.of(new AccuracyMetric(0f)),
                1, 1
        ).addCallback(new TrainerCallback() {
            @Override
            public boolean onEpochEnd(Trainer t, int epoch, List<Metric> m) {
                order.append("A");
                return false;
            }
        }).addCallback(new TrainerCallback() {
            @Override
            public boolean onEpochEnd(Trainer t, int epoch, List<Metric> m) {
                order.append("B");
                return false;
            }
        });

        trainer.train();

        assertEquals("AB", order.toString());
    }
}