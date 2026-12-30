package rawnet.code.autogradnet.tensor.core.metric;

import rawnet.code.autogradnet.tensor.AutoTensor;
import rawnet.code.autogradnet.tensor.Tensor;

/**
 * Метрика качества. Накапливает статистику по батчам/примерам, агрегирует
 * в {@link #result()}.
 */
public interface Metric {

    /** Обработать предсказание/истину. */
    void update(AutoTensor prediction, Tensor target);

    /** Агрегированный результат. */
    float result();

    /** Сброс. */
    void reset();

    /** Имя для логов. */
    String name();
}

