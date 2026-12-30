package rawnet.code.autogradnet.tensor.core.train.callback;

import rawnet.code.autogradnet.tensor.core.metric.Metric;
import rawnet.code.autogradnet.tensor.core.train.Trainer;

import java.util.List;

/**
 * Early stopping — callback, который останавливает обучение, если метрика
 * не улучшается.
 *
 * <p>Семантика:
 * <pre>
 *   если current &lt; best · (1 − minDelta):  → улучшение, best = current, stale = 0
 *   иначе:                                  → stale++
 *   если stale &gt;= patience:                → stop
 * </pre>
 *
 * <p><b>Относительный порог</b> ({@code minDelta} — доля от лучшего).
 * Например, {@code minDelta = 0.01} — «улучшение хотя бы на 1%».
 *
 * <p><b>Мониторится</b> метрика по индексу {@code metricIdx}
 * (по умолчанию 0 — первая).
 *
 * <p><b>Только {@link #onEpochEnd}.</b> На батчах не проверяем — метрика
 * считается после эпохи (на тесте).
 */
public class EarlyStopping implements TrainerCallback {

    private final int patience;
    private final float minDelta;
    private final int metricIdx;

    private float bestMetric = Float.MAX_VALUE;
    private int staleCount = 0;

    /**
     * @param patience  сколько эпох подряд без улучшения допустимо
     *                  ({@code >= 1})
     * @param minDelta  относительный порог улучшения в {@code (0, 1)};
     *                  {@code 0.01} — 1%
     * @param metricIdx индекс метрики в списке {@code metrics}
     * @throws IllegalArgumentException если параметры вне диапазона
     */
    public EarlyStopping(int patience, float minDelta, int metricIdx) {
        if (patience < 1)
            throw new IllegalArgumentException("patience >= 1, получено " + patience);
        if (minDelta <= 0f || minDelta >= 1f)
            throw new IllegalArgumentException("minDelta in (0, 1), получено " + minDelta);
        if (metricIdx < 0)
            throw new IllegalArgumentException("metricIdx >= 0, получено " + metricIdx);
        this.patience = patience;
        this.minDelta = minDelta;
        this.metricIdx = metricIdx;
    }

    /** Удобная перегрузка: мониторит первую метрику (idx=0). */
    public EarlyStopping(int patience, float minDelta) {
        this(patience, minDelta, 0);
    }

    /** @return лучшее значение мониторимой метрики */
    public float bestMetric() { return bestMetric; }

    /** @return сколько эпох подряд без улучшения */
    public int staleCount() { return staleCount; }

    @Override
    public boolean onEpochEnd(Trainer trainer, int epoch, List<Metric> metrics) {
        if (metrics.isEmpty()) return false;
        if (metricIdx >= metrics.size()) return false;

        float current = metrics.get(metricIdx).result();

        if (current < bestMetric * (1f - minDelta)) {
            bestMetric = current;
            staleCount = 0;
        } else {
            staleCount++;
        }
        return staleCount >= patience;
    }
}