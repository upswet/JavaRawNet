package rawnet.code.autogradnet.tensor.core.loss;

import rawnet.code.autogradnet.tensor.AutoTensor;
import rawnet.code.autogradnet.tensor.Tensor;

/**
 * Softmax + CrossEntropy, объединённые. Принимает <b>логиты</b>
 * (2D: {@code [batch, classes]}), target — one-hot (та же форма) или
 * индексы (1D: {@code [batch]}).
 *
 * <p>Формула: {@code L = −(1/batch)·Σ_i log softmax(z_i)[target_i]}.
 */
public class CrossEntropyLoss implements Loss {

    @Override
    public AutoTensor loss(AutoTensor logits, Tensor target) {
        if (logits.rank() != 2)
            throw new IllegalArgumentException("CrossEntropyLoss: logits должен быть 2D [batch, classes], получено rank=" + logits.rank());

        int batch = logits.shape()[0];
        int classes = logits.shape()[1];

        AutoTensor t;
        if (target.rank() == 2 && target.shape()[0] == batch && target.shape()[1] == classes) {
            t = AutoTensor.of(target, false);
        } else if (target.rank() == 1 && target.shape()[0] == batch) {
            float[] onehot = new float[batch * classes];
            for (int i = 0; i < batch; i++) {
                int idx = Math.round(target.get(i));
                if (idx < 0 || idx >= classes)
                    throw new IllegalArgumentException("CrossEntropyLoss: target[" + i + "]=" + idx + " вне [0, " + classes + ")");
                onehot[i * classes + idx] = 1f;
            }
            t = AutoTensor.of(onehot, false, batch, classes);
        } else {
            throw new IllegalArgumentException("CrossEntropyLoss: target должен быть [batch,classes] (one-hot) или [batch] (индексы), " + "получено " + java.util.Arrays.toString(target.shape()));
        }

        AutoTensor logProbs = logits.softmax().log();     // log_softmax — устойчиво
        AutoTensor tLogP = t.mul(logProbs);                // [batch, classes]
        AutoTensor negSum = tLogP.sum().neg();             // −Σ_i logP[target_i]
        return negSum.div(AutoTensor.scalar(batch).setRequiresGrad(false));   // / batch
    }
}
