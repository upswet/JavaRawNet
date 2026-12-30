package rawnet.code.autogradnet.tensor.core.train.callback;

import rawnet.code.autogradnet.tensor.AutoTensor;
import rawnet.code.autogradnet.tensor.core.metric.Metric;
import rawnet.code.autogradnet.tensor.core.train.Trainer;

import java.util.List;

/**
 * Callback для {@link Trainer}: вызывается на событиях цикла обучения.
 *
 * <p>Можно комбинировать несколько callback'ов — они вызываются
 * последовательно. Например:
 * <ul>
 *   <li>early stopping (по метрике);</li>
 *   <li>лог метрик (каждые N эпох);</li>
 *   <li>сохранение лучшей модели (когда метрика — максимум);</li>
 *   <li>изменение learning rate (по расписанию).</li>
 * </ul>
 *
 * <p><b>Два события.</b>
 * <ul>
 *   <li>{@link #onEpochEnd} — после каждой эпохи (после {@code test()});
 *       возвращает {@code true}, если нужно <b>остановить</b> обучение;</li>
 *   <li>{@link #onBatchEnd} — после каждого батча (перед {@code test()}).
 *       Возвращает {@code true}, если нужно остановить.</li>
 * </ul>
 *
 * <p>По умолчанию — no-op (возвращает {@code false}).
 */
public interface TrainerCallback {

    /**
     * После эпохи (после {@code test()}, перед логом/следующей эпохой).
     *
     * @param trainer тренер (доступ к params, метрикам)
     * @param epoch   номер эпохи (0-based)
     * @param metrics метрики после {@code test()} на этой эпохе
     * @return {@code true}, если нужно остановить обучение
     */
    default boolean onEpochEnd(Trainer trainer, int epoch, List<Metric> metrics) {
        return false;
    }

    /**
     * После батча (перед {@code test()}).
     *
     * @param trainer тренер
     * @param epoch   номер эпохи
     * @param batch   номер батча в эпохе (0-based)
     * @param params  параметры (можно изменить — например, lr)
     * @return {@code true}, если нужно остановить обучение
     */
    default boolean onBatchEnd(Trainer trainer, int epoch, int batch, AutoTensor[] params) {
        return false;
    }
}