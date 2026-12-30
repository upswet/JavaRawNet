package rawnet.code.autogradnet.tensor.core.loss;

import rawnet.code.autogradnet.tensor.AutoTensor;
import rawnet.code.autogradnet.tensor.Tensor;

import java.util.Arrays;

/**
 * Бинарная кросс-энтропия (BCE) — для multi-label классификации.
 * Принимает <b>логиты</b> (не вероятности); сигмоида — внутри.
 *
 * <p>Формула: {@code L = −mean(Σ [t·log σ(z) + (1−t)·log(1−σ(z))])}.
 *
 * <p>Численно устойчиво: {@code log σ(z) = −log(1 + e^{−z})} (softplus(−z)),
 * {@code log(1 − σ(z)) = −z − log(1 + e^{−z})} = softplus(z) − z.
 * Используем: {@code L_i = max(z, 0) − z·t + log(1 + e^{−|z|})}.
 */
public class BceLoss implements Loss {

    @Override
    public AutoTensor loss(AutoTensor logits, Tensor target) {
        if (!Arrays.equals(logits.shape(), target.shape()))
            throw new IllegalArgumentException("Форма не совпадает!");

        // Clamp logits до [-20, 20]:
        // - exp(20) = 4.85e8 — не переполняется (Float.MAX ~ 3.4e38).
        // - exp(-20) = 2.06e-9 — не переполняется.
        // - softplus(20) ≈ 20, softplus(-20) ≈ 2e-9.
        AutoTensor clipped = clamp(logits, -20f, 20f);

        AutoTensor t = AutoTensor.of(target, false);
        AutoTensor oneMinusT = t.neg().add(AutoTensor.scalar(1f).setRequiresGrad(false));

        AutoTensor softplusNegZ = clipped.neg().exp()
                .add(AutoTensor.scalar(1f).setRequiresGrad(false)).log();
        AutoTensor softplusZ = clipped.exp()
                .add(AutoTensor.scalar(1f).setRequiresGrad(false)).log();

        AutoTensor perElem = t.mul(softplusNegZ).add(oneMinusT.mul(softplusZ));
        return perElem.mean();
    }

    /** Clamp: x < min → min, x > max → max, иначе x. */
    private static AutoTensor clamp(AutoTensor x, float min, float max) {
        // Реализация через relu: clamp(x, min, max) = min + relu(x - min) - relu(x - max)
        // Но это — relu — не дифференцируемо в точках min/max.
        // Для BCE — приемлемо (градиент 0 вне [-20, 20] — модель уверена).
        AutoTensor minT = AutoTensor.scalar(min).setRequiresGrad(false);
        AutoTensor maxT = AutoTensor.scalar(max).setRequiresGrad(false);
        AutoTensor aboveMin = x.sub(minT).relu();
        AutoTensor aboveMax = x.sub(maxT).relu();
        return minT.add(aboveMin).sub(aboveMax);
    }
}