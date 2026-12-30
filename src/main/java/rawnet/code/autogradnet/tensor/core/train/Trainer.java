package rawnet.code.autogradnet.tensor.core.train;

import rawnet.code.autogradnet.tensor.AutoTensor;
import rawnet.code.autogradnet.tensor.Tensor;
import rawnet.code.autogradnet.tensor.core.loss.Loss;
import rawnet.code.autogradnet.tensor.core.metric.Metric;
import rawnet.code.autogradnet.tensor.core.optimizer.Optimizer;
import rawnet.code.autogradnet.tensor.core.train.callback.EarlyStopping;
import rawnet.code.autogradnet.tensor.core.train.callback.TrainerCallback;
import rawnet.code.autogradnet.tensor.core.train.regulaizer.GradientRegularizer;
import rawnet.code.dataset.Sample;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Random;

/**
 * Цикл обучения для {@code AutoTensor}-модели.
 *
 * <h2>Что такое «модель»</h2>
 * Модель задаётся функцией {@link ForwardFn}: {@code (x, params) → y},
 * где:
 * <ul>
 *   <li>{@code x} — входной {@link AutoTensor} (лист, {@code requiresGrad=false});</li>
 *   <li>{@code params} — обучаемые {@link AutoTensor} (листья, {@code requiresGrad=true});</li>
 *   <li>{@code y} — выход (логиты/вероятности) — {@link AutoTensor} с графом вычислений.</li>
 * </ul>
 * Пример MLP:
 * <pre>{@code
 * ForwardFn forward = (x, p) -> {
 *     AutoTensor h = x.matmul(p[0]).add(p[1]).relu();
 *     return h.matmul(p[2]).add(p[3]);
 * };
 * }</pre>
 *
 * <h2>Что делает Trainer</h2>
 * <ol>
 *   <li><b>Shuffle</b> обучающих примеров (Fisher–Yates) — новая перестановка
 *       в каждой эпохе (детерминированная: seed 42).</li>
 *   <li><b>Батчи</b> по {@code batchSize} (последний — короче).</li>
 *   <li>Для каждого батча:
 *     <ul>
 *       <li>обнулить {@code grad} у всех {@code params} ({@link #zeroParamGrad()});</li>
 *       <li>для каждого примера батча: {@code forward → loss → backward}
 *           (градиенты <b>накапливаются</b> в {@code params.grad});</li>
 *       <li>разделить накопленные градиенты на {@code actualBatch}
 *           ({@link #scaleParamGrad(float)}) — чтобы эффективный learning rate
 *           не зависел от размера батча;</li>
 *       <li>{@code optimizer.step(params)} — обновить параметры;</li>
 *       <li>вызвать callback'и {@link TrainerCallback#onBatchEnd}.</li>
 *     </ul>
 *   </li>
 *   <li><b>Test</b> после каждой эпохи: прогон по {@code testSamples},
 *       метрики {@link Metric#update(AutoTensor, Tensor)}.</li>
 *   <li>Вызвать callback'и {@link TrainerCallback#onEpochEnd}.</li>
 *   <li>Лог: эпоха, число батчей, метрики.</li>
 * </ol>
 *
 * <h2>Почему градиенты накапливаются и делятся на batchSize</h2>
 * {@code AutoTensor.backward()} <b>добавляет</b> градиент в {@code grad}
 * каждого узла ({@code +=}). Если вызвать {@code backward()} N раз
 * (по одному на пример), в {@code param.grad} окажется <b>сумма</b> градиентов
 * всех N примеров. Чтобы получить среднее (как у обычного mini-batch SGD),
 * перед {@code step} градиенты делятся на N.
 *
 * <h2>Клипинг градиентов</h2>
 * {@link #setClipNorm(float)} — глобальный клип L2-нормы градиента
 * (на батч). Если норма превышает {@code clipNorm}, градиенты
 * масштабируются на {@code clipNorm / norm}. {@code <= 0} — выключен.
 *
 * <h2>Регуляризаторы</h2>
 * {@link GradientRegularizer} — штрафы, добавляемые к градиентам после
 * {@code backward} и до {@code optimizer.step}. Можно добавить несколько
 * через {@link #addRegularizer(GradientRegularizer)} — применяются
 * последовательно. Пример:
 * <pre>{@code
 * trainer.addRegularizer(new L2Regularizer(1e-4f));
 * }</pre>
 *
 * <p><b>Порядок:</b> {@code backward} → {@code regularizer.apply} →
 * {@code scaleParamGrad} → {@code clipNorm} → {@code optimizer.step}.
 * Регуляризатор сам умножает штраф на {@code batchSize} — так эффективный
 * штраф {@code λ·θ} не зависит от размера батча.
 *
 * <h2>Почему {@code zeroGrad} — только у {@code params}, а не у всего графа</h2>
 * Промежуточные {@code AutoTensor} создаются <b>заново</b> на каждом
 * {@code forward} (новый граф — новые узлы — их {@code grad} = {@code null}).
 * Они не переживают между батчами. А {@code params} — <b>одни и те же
 * объекты</b> (листья) — их {@code grad} переживает батчи, поэтому обнулять
 * нужно именно их.
 *
 * <h2>Callback'и</h2>
 * {@link TrainerCallback} — хук на события обучения. Можно добавить
 * несколько через {@link #addCallback(TrainerCallback)} — вызываются
 * последовательно. Если callback вернул {@code true} — обучение
 * останавливается (остальные callback'и на этом событии не вызываются).
 *
 * <p>Типовые callback'и:
 * <ul>
 *   <li>{@link EarlyStopping} — остановка, если метрика не улучшается;</li>
 *   <li>лог метрик (свой);</li>
 *   <li>сохранение лучшей модели (свой);</li>
 *   <li>изменение learning rate (свой).</li>
 * </ul>
 *
 * <p><b>Два события:</b> {@link TrainerCallback#onEpochEnd} (после
 * {@code test()}, перед логом/следующей эпохой) и
 * {@link TrainerCallback#onBatchEnd} (после батча, перед {@code test()}).
 *
 * <h2>Пример: XOR с early stopping</h2>
 * <pre>{@code
 * List<Sample> xor = List.of(
 *         new Sample(new float[]{0, 0}, new float[]{0}),
 *         new Sample(new float[]{0, 1}, new float[]{1}),
 *         new Sample(new float[]{1, 0}, new float[]{1}),
 *         new Sample(new float[]{1, 1}, new float[]{0})
 * );
 *
 * AutoTensor W1 = AutoTensor.xavier(2, 2);
 * AutoTensor b1 = AutoTensor.zeros(2);
 * AutoTensor W2 = AutoTensor.xavier(1, 2);
 * AutoTensor b2 = AutoTensor.zeros(1);
 * AutoTensor[] params = {W1, b1, W2, b2};
 *
 * Trainer.ForwardFn forward = (x, p) -> {
 *     AutoTensor h = x.matmul(p[0]).add(p[1]).relu();
 *     return h.matmul(p[2]).add(p[3]);
 * };
 *
 * Trainer trainer = new Trainer(
 *         forward,
 *         new BceLoss(),
 *         new AdamOptimizer(0.01f),
 *         params,
 *         xor, xor,
 *         List.of(new AccuracyMetric(0f)),
 *         4, 500
 * ).addCallback(new EarlyStopping(20, 0.01f));   // early stop
 *
 * trainer.train();
 * }</pre>
 *
 * <h2>Что НЕ делает Trainer</h2>
 * <ul>
 *   <li>не сохраняет/загружает параметры (их {@code data} можно сохранить
 *       отдельно);</li>
 *   <li>не клипит градиенты (можно добавить — callback'ом на батче);</li>
 *   <li>не делает валидацию — только {@code test} после эпохи;</li>
 *   <li>не сохраняет «лучшие» параметры — это делает callback (свой).</li>
 * </ul>
 */
public class Trainer {

    /**
     * Функция прямого прохода: {@code (вход, параметры) → выход}.
     *
     * <p>Строит граф вычислений на {@link AutoTensor}. Не должна делать
     * {@code backward} — это делает {@link Trainer}.</p>
     */
    @FunctionalInterface
    public interface ForwardFn {
        AutoTensor forward(AutoTensor x, AutoTensor[] params);
    }

    // ==================== поля ====================

    private final ForwardFn forwardFn;
    private final Loss loss;
    private final Optimizer optimizer;
    /** Обучаемые параметры (листья графа) — одни и те же объекты между батчами. */
    private final AutoTensor[] params;
    private final List<Sample> trainSamples;
    private final List<Sample> testSamples;

    /**Список метрик*/
    private final List<Metric> metrics;

    /** Список регуляризаторов — применяются последовательно после backward. */
    private final List<GradientRegularizer> regularizers = new ArrayList<>();

    /** Глобальный клип L2-нормы градиентов; <= 0 — выключен. */
    private float clipNorm = 0f;

    private final int batchSize;
    private final int maxEpoch;
    /** Seed фиксированный — воспроизводимость shuffle. */
    private final Random rnd = new Random(42);

    /** Callback'и — вызываются на событиях обучения. */
    private final List<TrainerCallback> callbacks = new ArrayList<>();

    // ==================== конструктор ====================

    public Trainer(ForwardFn forwardFn,
                   Loss loss,
                   Optimizer optimizer,
                   AutoTensor[] params,
                   List<Sample> trainSamples,
                   List<Sample> testSamples,
                   List<Metric> metrics,
                   int batchSize,
                   int maxEpoch) {
        if (forwardFn == null)  throw new IllegalArgumentException("forwardFn == null");
        if (loss == null)       throw new IllegalArgumentException("loss == null");
        if (optimizer == null)  throw new IllegalArgumentException("optimizer == null");
        if (params == null)     throw new IllegalArgumentException("params == null");
        if (trainSamples == null || trainSamples.isEmpty())
            throw new IllegalArgumentException("trainSamples пуст");
        if (testSamples == null) testSamples = List.of();
        if (metrics == null)    metrics = List.of();
        if (batchSize < 1)      throw new IllegalArgumentException("batchSize >= 1");
        if (maxEpoch < 1)       throw new IllegalArgumentException("maxEpoch >= 1");

        this.forwardFn = forwardFn;
        this.loss = loss;
        this.optimizer = optimizer;
        this.params = params;
        this.trainSamples = trainSamples;
        this.testSamples = testSamples;
        this.metrics = metrics;
        this.batchSize = batchSize;
        this.maxEpoch = maxEpoch;
    }

    // ==================== callbacks ====================

    /**
     * Добавить callback. Можно несколько — вызываются последовательно
     * (порядок добавления). Если callback вернул {@code true} на событии —
     * обучение останавливается, остальные callback'и на этом событии
     * <b>не</b> вызываются.
     *
     * @param callback callback; не {@code null}
     * @return {@code this} для цепочек
     */
    public Trainer addCallback(TrainerCallback callback) {
        if (callback == null) throw new IllegalArgumentException("callback == null");
        callbacks.add(callback);
        return this;
    }

    /**
     * Добавить регуляризатор. Можно несколько — применяются в порядке добавления.
     *
     * @param r регуляризатор; не {@code null}
     * @return {@code this} для цепочек
     */
    public Trainer addRegularizer(GradientRegularizer r) {
        if (r == null) throw new IllegalArgumentException("regularizer == null");
        regularizers.add(r);
        return this;
    }

    /**
     * Установить глобальный клип L2-нормы градиентов (на батч).
     * {@code <= 0} — выключить.
     *
     * @param clipNorm порог нормы
     * @return {@code this}
     */
    public Trainer setClipNorm(float clipNorm) {
        this.clipNorm = clipNorm;
        return this;
    }

    /** @return копия списка callback'ов (для отладки/инспекции). */
    public List<TrainerCallback> callbacks() {
        return List.copyOf(callbacks);
    }

    // ==================== train ====================

    /**
     * Запустить обучение: {@code maxEpoch} эпох. После каждой эпохи —
     * {@link #test()} (метрики на {@code testSamples}), лог, callback'и
     * {@link TrainerCallback#onEpochEnd}. После каждого батча — callback'и
     * {@link TrainerCallback#onBatchEnd}.
     */
    public void train() {
        for (int epoch = 0; epoch < maxEpoch; epoch++) {
            // 1. Перемешать копию (исходный список не трогаем).
            List<Sample> shuffled = new ArrayList<>(trainSamples);
            Collections.shuffle(shuffled, rnd);

            int batches = 0;
            for (int start = 0; start < shuffled.size(); start += batchSize) {
                int end = Math.min(start + batchSize, shuffled.size());
                int actualBatch = end - start;

                // 2. Обнулить grad параметров (промежуточные — новые на каждом forward).
                zeroParamGrad();

                // 3. Для каждого примера батча: forward → loss → backward.
                //    Градиенты накапливаются в params (через accum в AutoTensor).
                for (int k = start; k < end; k++) {
                    Sample s = shuffled.get(k);
                    // x — 2D [1, features] (batch=1): чтобы matmul работал.
                    // target — 2D [1, len] (batch=1, classes/1).
                    AutoTensor x = AutoTensor.of(s.getInputs(), false, 1, s.getInputs().length);
                    Tensor target = Tensor.of(s.getTargets(), 1, s.getTargets().length);

                    AutoTensor y = forwardFn.forward(x, params);
                    AutoTensor l = loss.loss(y, target);
                    l.backward();
                }

                // Регуляризаторы — ДО scaleParamGrad (они сами умножают на batchSize).
                for (GradientRegularizer r : regularizers) {
                    r.apply(params, actualBatch);
                }

                // 4. Усреднить градиенты по батчу: grad /= actualBatch.
                //    Иначе эффективный lr = lr * actualBatch (зависит от размера батча).
                scaleParamGrad(1f / actualBatch);

                // Глобальный клип по L2-норме градиента (на батч).
                if (clipNorm > 0f) {
                    double normSq = 0.0;
                    for (AutoTensor p : params) {
                        Tensor g = p.grad();
                        if (g == null) continue;
                        for (float v : g.data) normSq += v * v;
                    }
                    double norm = Math.sqrt(normSq);
                    if (norm > clipNorm) {
                        float scale = (float) (clipNorm / norm);
                        for (AutoTensor p : params) {
                            Tensor g = p.grad();
                            if (g == null) continue;
                            for (int i = 0; i < g.data.length; i++) g.data[i] *= scale;
                        }
                    }
                }

                // 5. Шаг оптимизатора (in-place обновление params.data).
                optimizer.step(params);

                // 6. Callback'и после батча (перед test). Если любой вернул true —
                //    остановка (сразу, без test этой эпохи).
                if (fireBatchEnd(epoch, batches)) {
                    System.out.println("Остановка по callback после батча "
                            + batches + " эпохи " + epoch);
                    return;
                }
                batches++;
            }

            // 7. Метрики на test + лог.
            test();
            StringBuilder sb = new StringBuilder();
            sb.append(String.format("Epoch %d/%d (%d batches). ", epoch, maxEpoch, batches));
            for (Metric m : metrics) {
                sb.append(m.name()).append('=').append(m.result()).append("  ");
            }
            System.out.println(sb);

            // 8. Callback'и после эпохи. Если любой вернул true — остановка.
            if (fireEpochEnd(epoch)) {
                System.out.println("Остановка по callback после эпохи " + epoch);
                break;
            }
        }
    }

    // ==================== helpers ====================

    /**
     * Вызвать {@link TrainerCallback#onBatchEnd} для всех callback'ов.
     * Если какой-то вернул {@code true} — остановиться (остальные не зовём).
     *
     * @return {@code true}, если нужно остановить обучение
     */
    private boolean fireBatchEnd(int epoch, int batch) {
        for (TrainerCallback cb : callbacks) {
            if (cb.onBatchEnd(this, epoch, batch, params)) return true;
        }
        return false;
    }

    /**
     * Вызвать {@link TrainerCallback#onEpochEnd} для всех callback'ов.
     * Если какой-то вернул {@code true} — остановиться (остальные не зовём).
     *
     * @return {@code true}, если нужно остановить обучение
     */
    private boolean fireEpochEnd(int epoch) {
        for (TrainerCallback cb : callbacks) {
            if (cb.onEpochEnd(this, epoch, metrics)) return true;
        }
        return false;
    }

    /**
     * Обнуляет {@code grad} у всех параметров. Промежуточные узлы графа
     * не трогаем — они создаются заново на каждом {@code forward}.
     */
    private void zeroParamGrad() {
        for (AutoTensor p : params) {
            Tensor g = p.grad();
            if (g == null) continue;
            zeroTensor(g);
        }
    }

    /**
     * Умножает {@code grad} всех параметров на {@code scale}
     * (используется для усреднения по батчу: {@code scale = 1/actualBatch}).
     */
    private void scaleParamGrad(float scale) {
        for (AutoTensor p : params) {
            Tensor g = p.grad();
            if (g == null) continue;
            int n = g.size();
            int[] idx = new int[g.rank()];
            for (int f = 0; f < n; f++) {
                Tensor.unflatten(f, g.shape(), idx);
                g.set(g.get(idx) * scale, idx);
            }
        }
    }

    /** Заполняет тензор нулями (in-place). */
    private void zeroTensor(Tensor t) {
        int n = t.size();
        int[] idx = new int[t.rank()];
        for (int f = 0; f < n; f++) {
            Tensor.unflatten(f, t.shape(), idx);
            t.set(0f, idx);
        }
    }

    /**
     * Прогон по {@code testSamples}: сброс метрик → для каждого примера
     * {@code forward → metric.update}. Метрики получают <b>логиты</b>
     * (не вероятности) — {@link Metric} сам решает, как их трактовать
     * (например, {@code AccuracyMetric} — argmax для 2D, threshold для 1D).
     */
    private void test() {
        for (Metric m : metrics) m.reset();
        for (Sample s : testSamples) {
            AutoTensor x = AutoTensor.of(s.getInputs(), false, 1, s.getInputs().length);
            Tensor target = Tensor.of(s.getTargets(), 1, s.getTargets().length);
            AutoTensor y = forwardFn.forward(x, params);
            for (Metric m : metrics) m.update(y, target);
        }
    }
}