package rawnet.code.autogradnet.tensor.core.optimizer;

import rawnet.code.autogradnet.tensor.AutoTensor;

/**
 * Оптимизатор для {@link AutoTensor}. Применяет обновление к параметрам
 * (листьям графа) на основе их {@code grad}.
 *
 * <p>Вызывается <b>после</b> {@code loss.backward()}: градиенты уже
 * накоплены в {@code param.grad()}. Оптимизатор обновляет {@code param.data}
 * in-place.
 *
 * <p><b>zeroGrad.</b> Оптимизатор <b>не</b> обнуляет градиенты —
 * вызывающий делает {@code loss.zeroGrad()} перед следующим backward
 * (или сам оптимизатор — по желанию, см. реализации).
 */
public interface Optimizer {

    /**
     * Шаг оптимизатора: обновить параметры на основе их {@code grad}.
     *
     * @param params параметры (листья графа с {@code grad != null});
     *               не {@code null}
     */
    void step(AutoTensor[] params);
}