package rawnet.code.net.core.regularizer.ewc;

import rawnet.code.dataset.NInputSample;
import rawnet.code.dataset.Sample;
import rawnet.code.net.core.loss.Loss;
import rawnet.code.net.layers.Layer;
import rawnet.code.net.model.Model;
import rawnet.code.net.model.NInputModel;

import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Подсчёт диагонали матрицы Фишера для всех слоёв модели.
 *
 * <p><b>Формула.</b> {@code F_i = E[(dL/dθ_i)²]} — среднее по выборке
 * квадрата градиента лосса по каждому параметру.
 *
 * <p><b>Алгоритм.</b> Для каждого примера:
 * <ol>
 *   <li>{@code model.zeroGrad()};</li>
 *   <li>{@code forward(x, false)} (для {@code NInputModel} — {@code forwardN});</li>
 *   <li>{@code loss.derivative(y, t, dOut)};</li>
 *   <li>{@code backward(dOut)} (для {@code NInputModel} — {@code backwardN});</li>
 *   <li>для каждого слоя — {@code gradientArrays()} → квадрат → аккумулятор.</li>
 * </ol>
 * После всех примеров — деление на N.
 *
 * <p><b>Выборка передаётся снаружи.</b> Для аппроксимации достаточно
 * подвыборки (например, 1000 примеров); полная выборка — долго (каждый
 * пример — forward+backward). Пользователь сам режет выборку.
 *
 * <p><b>θ*</b> (снимок весов) сохраняется в момент вызова — через
 * {@code layer.weightArrays()}. Для {@code Functional} ключи — имена
 * узлов (сохраняются в {@code save}/{@code load}).
 *
 * <p><b>Ключи.</b> Как в {@link Model#layers()}: {@code Sequence} →
 * {@code "layer" + index}, {@code Functional} → {@code node.name}.
 */
public final class FisherInformation {

    private FisherInformation() {}

    /**
     * Посчитать Фишер для всех слоёв модели.
     *
     * @param model   модель ({@code Sequence} или {@code Functional})
     * @param samples выборка ({@link Sample} или {@link NInputSample});
     *                не {@code null}, не пуста
     * @param loss    функция потерь; не {@code null}
     * @return {@link Fisher} с {@code fisher} и {@code thetaStar}
     * @throws IllegalArgumentException      если выборка пуста или {@code loss == null}
     * @throws UnsupportedOperationException если модель не поддерживает
     *                                       {@link Model#layers()}
     */
    public static Fisher compute(Model model, List<?> samples, Loss loss) {
        if (model == null)  throw new IllegalArgumentException("model == null");
        if (loss == null)   throw new IllegalArgumentException("loss == null");
        if (samples == null || samples.isEmpty())
            throw new IllegalArgumentException("FisherInformation: выборка пуста");

        Map<String, Layer> layers = model.layers();

        // thetaStar — снимок весов ДО подсчёта (веса не меняются в процессе).
        Map<String, float[][][]> thetaStar = new LinkedHashMap<>();
        for (Map.Entry<String, Layer> e : layers.entrySet()) {
            thetaStar.put(e.getKey(), deepCopy(e.getValue().weightArrays()));
        }

        // Аккумуляторы квадратов градиентов (та же форма, что weightArrays).
        Map<String, float[][][]> acc = new LinkedHashMap<>();
        for (Map.Entry<String, Layer> e : layers.entrySet()) {
            acc.put(e.getKey(), zeroLike(e.getValue().weightArrays()));
        }

        int n = samples.size();
        float[] dOut = null;

        for (Object obj : samples) {
            model.zeroGrad();

            float[] y;
            float[] t;
            if (model instanceof NInputModel nm && obj instanceof NInputSample ns) {
                y = nm.forwardN(ns.getInputs(), false);
                t = ns.getTargets();
            } else if (obj instanceof Sample s) {
                y = model.forward(s.getInputs(), false);
                t = s.getTargets();
            } else {
                throw new IllegalArgumentException(
                        "FisherInformation: ожидался Sample или NInputSample, получен "
                                + (obj == null ? "null" : obj.getClass().getName()));
            }

            if (dOut == null || dOut.length != y.length) dOut = new float[y.length];
            loss.derivative(y, t, dOut);

            if (model instanceof NInputModel nm) nm.backwardN(dOut);
            else model.backward(dOut);

            for (Map.Entry<String, Layer> e : layers.entrySet()) {
                float[][][] g = e.getValue().gradientArrays();
                float[][][] a = acc.get(e.getKey());
                for (int i = 0; i < g.length; i++) {
                    for (int r = 0; r < g[i].length; r++) {
                        float[] gr = g[i][r];
                        float[] ar = a[i][r];
                        for (int c = 0; c < gr.length; c++) {
                            float v = gr[c];
                            ar[c] += v * v;
                        }
                    }
                }
            }
        }

        // Делим на N.
        float invN = 1f / n;
        Map<String, float[][][]> fisher = new LinkedHashMap<>();
        for (Map.Entry<String, float[][][]> e : acc.entrySet()) {
            float[][][] a = e.getValue();
            for (float[][] m : a)
                for (float[] row : m)
                    for (int c = 0; c < row.length; c++) row[c] *= invN;
            fisher.put(e.getKey(), a);
        }

        return new Fisher(fisher, thetaStar);
    }

    /** Глубокая копия массива матриц. */
    private static float[][][] deepCopy(float[][][] src) {
        float[][][] dst = new float[src.length][][];
        for (int i = 0; i < src.length; i++) {
            dst[i] = new float[src[i].length][];
            for (int r = 0; r < src[i].length; r++) {
                dst[i][r] = src[i][r].clone();
            }
        }
        return dst;
    }

    /** Массив той же формы, что {@code src}, заполненный нулями. */
    private static float[][][] zeroLike(float[][][] src) {
        float[][][] dst = new float[src.length][][];
        for (int i = 0; i < src.length; i++) {
            dst[i] = new float[src[i].length][];
            for (int r = 0; r < src[i].length; r++) {
                dst[i][r] = new float[src[i][r].length];
            }
        }
        return dst;
    }
}