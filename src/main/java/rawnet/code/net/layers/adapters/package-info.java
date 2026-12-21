/**
 * Адаптеры — обучаемые «надстройки» к замороженной базе.
 *
 * <p>Идея: базовые слои (обычно {@code DenseLayer}, обёрнутый в
 * {@code DenseFrozenLayer}) не обновляются, а небольшая обучаемая
 * надстройка подстраивает их под новую задачу. Это нужно для
 * continual learning (не забыть старое при дообучении), transfer learning
 * (подстроить предобученную модель) и экономии параметров.
 *
 * <h2>Что здесь есть</h2>
 * <ul>
 *   <li>{@link rawnet.code.net.layers.adapters.LoRALayer} — residual
 *       low-rank adapter: {@code y = x + (alpha/rank)·B·A·x}, где
 *       {@code A: [rank][D]}, {@code B: [D][rank]}. Обучаются только
 *       {@code A} и {@code B}; база — заморожена.</li>
 * </ul>
 *
 * <h2>Как использовать</h2>
 * <pre>{@code
 * // Заморозить все Dense и добавить LoRA после каждого:
 * Sequence base = (Sequence) Model.load(path);
 * Layer[] layers = base.layersForPrint();
 * List<Layer> lora = new ArrayList<>();
 * for (Layer l : layers) {
 *     if (l instanceof DenseLayer d) {
 *         lora.add(new DenseFrozenLayer(d));
 *         lora.add(new LoRALayer.Dto(4, 4).create(d.outputShape()));
 *     } else {
 *         lora.add(l);
 *     }
 * }
 * Sequence model = Sequence.ofLayers(lora);
 * }</pre>
 *
 * <h2>Соглашения</h2>
 * <ul>
 *   <li>Адаптер — обычный {@link rawnet.code.net.layers.Layer}: вставляется
 *       в {@code Sequence}/{@code Functional}, сериализуется через
 *       {@code save/load}, участвует в {@code zeroGrad/update/gradNormSq/scaleGrad}.</li>
 *   <li>Адаптер <b>не</b> оборачивает базу — он ставится <b>после</b> неё
 *       (см. {@code DenseFrozenLayer}). Это даёт композицию: база + один
 *       или несколько адаптеров подряд.</li>
 *   <li>База обычно заморожена ({@code DenseFrozenLayer}), но технически
 *       адаптер работает и после обычного слоя.</li>
 * </ul>
 */
package rawnet.code.net.layers.adapters;