package rawnet.code.autogradnet.tensor.core.loss;


import rawnet.code.autogradnet.tensor.AutoTensor;
import rawnet.code.autogradnet.tensor.Tensor;

/**
 * Функция потерь для {@link AutoTensor}.
 *
 * <p>Принимает предсказание ({@code AutoTensor} с графом) и целевой
 * тензор ({@code Tensor} — константа, без градиента). Возвращает
 * скалярный {@code AutoTensor} — на нём можно вызвать {@code backward()}.
 *
 * <p>Целевой тензор может быть как {@code AutoTensor}, так и просто
 * {@code Tensor} — он трактуется как константа (градиент по нему не идёт).
 *
 * Правило: loss сам «доделывает» активацию (BCE — sigmoid, CE — softmax), модель — без. MSE — ничего не доделывает → модель — Linear (или sigmoid, если хотим ограничить выход).
 */
public interface Loss {

    /**
     * Вычисляет loss — скалярный {@code AutoTensor} формы {@code [1]}.
     *
     * @param predicted выход модели (логиты/вероятности); не {@code null}
     * @param target    целевой тензор; не {@code null}
     * @return скалярный {@code AutoTensor} — на нём можно вызвать {@code backward()}
     */
    AutoTensor loss(AutoTensor predicted, Tensor target);
}