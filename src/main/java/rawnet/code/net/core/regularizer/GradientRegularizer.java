package rawnet.code.net.core.regularizer;

import rawnet.code.net.core.Persistable;
import rawnet.code.net.core.regularizer.ewc.EwcGradientRegularizer;
import rawnet.code.net.model.Model;

/**
 * Регуляризатор, который добавляет штраф к <b>градиентам</b> модели
 * после {@code backward}.
 *
 * <p><b>Простыми словами.</b> Обычный лосс зависит от данных:
 * {@code loss(predicted, target)} — его градиент считается в
 * {@code backward} и накапливается в слоях. А этот регуляризатор —
 * это <b>дополнительный штраф, который от данных не зависит</b>:
 * он зависит только от самих весов ({@code θ}) и, может быть, от
 * сохранённых ранее весов ({@code θ*}) или матрицы важности ({@code F}).
 *
 * <p>Такой штраф нельзя выразить через {@link rawnet.code.net.core.loss.Loss}
 * (он смотрит только на {@code predicted} и {@code target}), поэтому его
 * добавляют <b>напрямую к накопленным градиентам</b> —
 * {@code layer.gradientArrays()} — <b>после</b> {@code backward} и
 * <b>до</b> {@code optimizer.update(...)}.
 *
 * <h2>Что покрывается</h2>
 * <ul>
 *   <li><b>EWC</b> ({@link EwcGradientRegularizer}):
 *       {@code g += λ·F·(θ − θ*)};</li>
 *   <li><b>L2 / weight decay</b> (для SGD, где нет decoupled WD):
 *       {@code g += λ·θ};</li>
 *   <li><b>L1 / sparsity</b>: {@code g += λ·sign(θ)};</li>
 *   <li><b>gradient centralization</b>, <b>gradient noise</b>,
 *       <b>pruning masks</b>, <b>per-layer clipping</b> —
 *       всё, что манипулирует градиентами без обращения к данным.</li>
 * </ul>
 *
 * <h2>Что <b>НЕ</b> покрывается</h2>
 * <p>Методы, которым нужны <b>данные</b> или <b>forward</b>:
 * LwF (дистилляция на старых примерах), Replay (подмешивание старых
 * примеров в батч), VAT / adversarial training, WGAN-GP, mixup.
 * Для них — другие хуки (data-level, batch-level), не этот интерфейс.
 *
 * <h2>Когда вызывается</h2>
 * <p>{@code ModelTraining.train()} вызывает
 * {@code regularizer.apply(model, actualBatch)} <b>после</b> цикла
 * {@code backward} по батчу и <b>до</b> {@code applyClip}/{@code update}
 * (см. {@link rawnet.code.net.model.ModelTraining#setRegularizer}). Так
 * клип ограничивает <b>полный</b> градиент (loss + штраф), а не только
 * loss-часть.
 *
 * <p><b>Сериализация.</b> Наследует {@link Persistable} — сохраняется
 * в {@code .model.train} (через {@link Persistables#save}). Для
 * stateful-регуляризаторов (EWC) это состояние ({@code Fisher}),
 * для stateless (L1/L2) — только {@code lambda}. При resume
 * восстанавливается автоматически; {@code load} у {@code EwcGradientRegularizer}
 * сбрасывает {@code Fisher} (пересчитывать не нужно).
 */
public interface GradientRegularizer extends Persistable {

    /**
     * Добавить штраф к накопленным градиентам всех слоёв модели.
     *
     * <p><b>Контракт.</b> Метод <b>должен</b> изменять только градиенты
     * (через {@code layer.gradientArrays()}), не веса и не что-либо ещё.
     * Вызывается в том же потоке, что {@code backward}/{@code update}.
     *
     * <p><b>batchSize.</b> Передаётся, потому что оптимизатор
     * ({@code optimizer.update(...)}) делит накопленные градиенты на
     * {@code batchSize}. Если штраф <b>не зависит</b> от примера (как EWC),
     * реализация должна умножить его на {@code batchSize}, чтобы после
     * деления эффективный штраф был {@code λ·F·(θ−θ*)} (не зависел от
     * размера батча).
     *
     * @param model     модель
     * @param batchSize размер батча, по которому накоплены градиенты
     *                  ({@code > 0})
     */
    void apply(Model model, int batchSize);
}