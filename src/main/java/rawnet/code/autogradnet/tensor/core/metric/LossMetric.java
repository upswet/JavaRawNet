package rawnet.code.autogradnet.tensor.core.metric;

import rawnet.code.autogradnet.tensor.AutoTensor;
import rawnet.code.autogradnet.tensor.Tensor;
import rawnet.code.autogradnet.tensor.core.loss.Loss;

/**
 * Обёртка над {@link Loss}, представляющая её как {@link Metric}.
 *
 * <h2>Зачем</h2>
 * {@link Metric} считают метрики (accuracy, F1, ...), а {@link Loss} —
 * функцию, которую <i>оптимизирует</i> сеть. Полезно видеть обе на
 * одной выборке одновременно:
 * <ul>
 *   <li>loss падает, а метрика нет → метрика плохо согласована с задачей;</li>
 *   <li>loss не падает → проблема в модели/данных/гиперпараметрах;</li>
 *   <li>loss и метрика падают согласованно → всё в порядке.</li>
 * </ul>
 *
 * <h2>Использование</h2>
 * <pre>{@code
 * Loss loss = new MseLoss();
 * Trainer trainer = new Trainer(...,
 *         List.of(new LossMetric(loss), new AccuracyMetric()),
 *         64, 100);
 * }</pre>
 *
 * <p><b>Не влияет на обучение.</b> Метрика только измеряет — она не
 * участвует в backward/update.
 */
public class LossMetric implements Metric {

    private final Loss loss;

    private double sum;
    private int n;

    /**
     * @param loss функция потерь; не {@code null}
     */
    public LossMetric(Loss loss) {
        if (loss == null) throw new IllegalArgumentException("loss == null");
        this.loss = loss;
    }

    /**
     * {@inheritDoc}
     *
     * <p>Вызывает {@code loss.loss(prediction, target)} — <b>скаляр</b>
     * (mean по элементам). Накапливает сумму и счётчик.
     *
     * @param prediction выход модели (логиты/вероятности)
     * @param target     целевой тензор
     */
    @Override
    public void update(AutoTensor prediction, Tensor target) {
        sum += loss.loss(prediction, target).get(0);
        n++;
    }

    /** @return среднее loss по всем накопленным примерам */
    @Override
    public float result() {
        return n == 0 ? 0f : (float) (sum / n);
    }

    @Override
    public void reset() {
        sum = 0;
        n = 0;
    }

    @Override
    public String name() {
        return "Loss(" + loss.getClass().getSimpleName() + ")";
    }
}