package rawnet.code.autogradnet.tensor.core.metric;


import rawnet.code.autogradnet.tensor.AutoTensor;
import rawnet.code.autogradnet.tensor.Tensor;

/**
 * Точность классификации.
 * <ul>
 *   <li>для 2D-логитов {@code [batch, classes]} — argmax по классам;</li>
 *   <li>для скалярного/1D выхода — порог {@code threshold} (по умолчанию 0.5).</li>
 * </ul>
 * Target: {@code [batch, classes]} (one-hot) или {@code [batch]} (индексы).
 */
public class AccuracyMetric implements Metric {

    private final float threshold;
    private long correct = 0;
    private long total = 0;

    public AccuracyMetric() { this(0.5f); }
    public AccuracyMetric(float threshold) { this.threshold = threshold; }

    @Override
    public void update(AutoTensor prediction, Tensor target) {
        if (prediction.rank() == 2) {
            int batch = prediction.shape()[0];
            int classes = prediction.shape()[1];
            boolean targetIsOneHot =
                    target.rank() == 2 && target.shape()[0] == batch && target.shape()[1] == classes;

            for (int i = 0; i < batch; i++) {
                int predClass = 0;
                float best = prediction.get(i, 0);
                for (int c = 1; c < classes; c++) {
                    float v = prediction.get(i, c);
                    if (v > best) { best = v; predClass = c; }
                }
                int trueClass;
                if (targetIsOneHot) {
                    trueClass = 0;
                    float bestT = target.get(i, 0);
                    for (int c = 1; c < classes; c++) {
                        float v = target.get(i, c);
                        if (v > bestT) { bestT = v; trueClass = c; }
                    }
                } else {
                    trueClass = Math.round(target.get(i));
                }
                if (predClass == trueClass) correct++;
                total++;
            }
        } else {
            // scalar / 1D — threshold
            int n = prediction.size();
            for (int i = 0; i < n; i++) {
                int[] idx = new int[prediction.rank()];
                Tensor.unflatten(i, prediction.shape(), idx);
                float p = prediction.get(idx);
                int predClass = p >= threshold ? 1 : 0;
                float t = target.rank() == 0 ? target.get() : target.get(idx);
                int trueClass = t >= threshold ? 1 : 0;
                if (predClass == trueClass) correct++;
                total++;
            }
        }
    }

    @Override public float result() { return total == 0 ? 0f : (float) correct / total; }
    @Override public void reset() { correct = 0; total = 0; }
    @Override public String name() { return "Accuracy"; }
}
