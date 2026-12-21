/**
 * Базовые слои нейросети: полносвязные, активации, нормализации,
 * dropout, эмбеддинги, позиционное кодирование.
 *
 * <h2>Что здесь есть</h2>
 * <ul>
 *   <li>{@link rawnet.code.net.layers.core.DenseLayer} — полносвязный
 *       слой {@code y = W·x + b} (без активации; активация — отдельным
 *       {@link rawnet.code.net.layers.core.ActivationLayer});</li>
 *   <li>{@link rawnet.code.net.layers.core.DenseFrozenLayer} — замороженная
 *       обёртка над готовым {@code DenseLayer} (для transfer learning,
 *       LoRA, EWC);</li>
 *   <li>{@link rawnet.code.net.layers.core.ActivationLayer} — поэлементная
 *       активация {@code y = f(x)} (без параметров);</li>
 *   <li>{@link rawnet.code.net.layers.core.DropoutLayer} — inverted dropout
 *       ({@code p} — вероятность выключить);</li>
 *   <li>{@link rawnet.code.net.layers.core.LayerNormLayer} — LayerNorm
 *       (нормировка по всем признакам примера);</li>
 *   <li>{@link rawnet.code.net.layers.core.InstanceNormLayer} — InstanceNorm
 *       (нормировка по каналам примера);</li>
 *   <li>{@link rawnet.code.net.layers.core.EmbeddingLayer} — таблица
 *       эмбеддингов {@code flat(T) → seq(T, dModel)}, с dense/sparse
 *       обновлением;</li>
 *   <li>{@link rawnet.code.net.layers.core.PositionalEncodingLayer} —
 *       синусоидальное позиционное кодирование (Vaswani et al., 2017);</li>
 *   <li>{@link rawnet.code.net.layers.core.TimeDistributedDenseLayer} —
 *       одна {@code Dense}-матрица, применяемая к каждому токену
 *       последовательности независимо.</li>
 * </ul>
 *
 * <h2>Соглашения</h2>
 * <ul>
 *   <li>Слои с параметрами реализуют {@code zeroGrad/update/gradNormSq/scaleGrad}
 *       и сериализуют веса через {@code save/load}; слои без параметров —
 *       no-op / {@code 0}.</li>
 *   <li>Активация — <b>отдельный</b> слой ({@code ActivationLayer}), не
 *       часть {@code DenseLayer}. Это даёт композицию: {@code Dense →
 *       Activation → Dense → …}, и позволяет менять активацию, не меняя
 *       матрицу весов.</li>
 *   <li>Инициализация весов — через {@code Layer.initLimit(activate,
 *       fanIn, fanOut)}. Подсказка о будущей активации передаётся через
 *       {@code pendingActivate} (см. {@code DenseLayer.Dto},
 *       {@code ConvLayer.Dto}, {@code Sequence.of}, {@code LayerSpec}) —
 *       Xavier для Sigmoid/Tanh/Linear, He для LeakyReLU/GELU/SiLU/Mish.</li>
 *   <li>Слои с формами {@code flat}/{@code seq}/{@code cnn} — проверяют
 *       совместимость в {@code allocateBuffers}, бросают
 *       {@code IllegalArgumentException} с понятным сообщением.</li>
 *   <li>{@code DenseLayer}/{@code ConvLayer} — без активации; активация
 *       ставится следующим слоем.</li>
 * </ul>
 *
 * <h2>Что где искать</h2>
 * <ul>
 *   <li>полносвязные: {@code DenseLayer}, {@code DenseFrozenLayer},
 *       {@code TimeDistributedDenseLayer};</li>
 *   <li>активации: {@code ActivationLayer} (обёртка), реализации —
 *       в {@code rawnet.code.net.core.activate};</li>
 *   <li>нормализации: {@code LayerNormLayer}, {@code InstanceNormLayer};</li>
 *   <li>регуляризация: {@code DropoutLayer};</li>
 *   <li>эмбеддинги: {@code EmbeddingLayer};</li>
 *   <li>позиционное кодирование: {@code PositionalEncodingLayer}.</li>
 * </ul>
 */
package rawnet.code.net.layers.core;