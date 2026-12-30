package rawnet.code.autogradnet.tensor.core.loss;

import rawnet.code.autogradnet.tensor.AutoTensor;
import rawnet.code.autogradnet.tensor.Tensor;

/**
 * MSE: {@code mean((pred − target)²)}.
 *
 * <p>Принимает предсказание и target одинаковой формы. Результат — скаляр
 * {@code [1]}.
 */
public class MseLoss implements Loss {

    @Override
    public AutoTensor loss(AutoTensor predicted, Tensor target) {
        if (!java.util.Arrays.equals(predicted.shape(), target.shape()))
            throw new IllegalArgumentException("MseLoss: формы не совпадают: " + java.util.Arrays.toString(predicted.shape()) + " vs " + java.util.Arrays.toString(target.shape()));
        AutoTensor diff = predicted.sub(target);
        // diff² — mul с собой (broadcast не нужен — формы совпадают)
        AutoTensor sq = diff.mul(diff);
        return sq.mean();
    }
}