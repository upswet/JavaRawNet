package rawnet.code.autogradnet.tensor.core.train.regulaizer;

import rawnet.code.autogradnet.tensor.AutoTensor;

/**
 * Регуляризатор: добавляет штраф к накопленным градиентам параметров.
 *
 * <p>Вызывается {@link rawnet.code.autogradnet.tensor.core.train.Trainer}
 * <b>после</b> накопления градиентов батча и <b>до</b> {@code scaleParamGrad}/
 * {@code optimizer.step}.
 *
 * <p><b>Простыми словами.</b> Обычный лосс зависит от данных
 * ({@code predicted, target}). А регуляризатор — это <b>дополнительный
 * штраф, не зависящий от данных</b>: только от весов ({@code θ}) и,
 * может быть, от сохранённых ранее весов ({@code θ*}) или важности ({@code F}).
 *
 * <h2>Что покрывается</h2>
 * <ul>
 *   <li><b>EWC</b>: {@code g += λ·F·(θ − θ*)};</li>
 *   <li><b>L2 / weight decay</b>: {@code g += λ·θ};</li>
 *   <li><b>L1</b>: {@code g += λ·sign(θ)};</li>
 *   <li>gradient noise, pruning masks, per-layer clipping, ...</li>
 * </ul>
 *
 * <h2>Что НЕ покрывается</h2>
 * Методы, которым нужны <b>данные</b> или <b>forward</b>: LwF (дистилляция),
 * replay (подмешивание старых примеров), VAT, mixup. Для них — другие хуки.
 */
public interface GradientRegularizer {

    /**
     * Добавить штраф к накопленным градиентам всех параметров.
     *
     * <p><b>Контракт.</b> Метод должен изменять только градиенты
     * ({@code param.grad()}), не веса.
     *
     * @param params    параметры модели (листья графа); не {@code null}
     * @param batchSize размер батча, по которому накоплены градиенты
     *                  ({@code > 0})
     */
    void apply(AutoTensor[] params, int batchSize);
}