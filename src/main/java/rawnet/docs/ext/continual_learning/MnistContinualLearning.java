package rawnet.docs.ext.continual_learning;

import lombok.SneakyThrows;
import lombok.extern.slf4j.Slf4j;
import rawnet.code.dataset.Sample;
import rawnet.code.dataset.SampleDataset;
import rawnet.code.net.core.activate.LeakyRelu;
import rawnet.code.net.core.loss.SoftmaxCrossEntropy;
import rawnet.code.net.core.metric.Accuracy;
import rawnet.code.net.core.optimizator.AdamW;
import rawnet.code.net.core.regularizer.L2GradientRegularizer;
import rawnet.code.net.core.regularizer.ewc.EwcGradientRegularizer;
import rawnet.code.net.core.regularizer.ewc.Fisher;
import rawnet.code.net.core.regularizer.ewc.FisherInformation;
import rawnet.code.net.layers.Layer;
import rawnet.code.net.layers.adapters.LoRALayer;
import rawnet.code.net.layers.core.ActivationLayer;
import rawnet.code.net.layers.core.DenseLayer;
import rawnet.code.net.layers.core.DropoutLayer;
import rawnet.code.net.model.Model;
import rawnet.code.net.model.ModelTraining;
import rawnet.code.net.model.sequence.Sequence;
import rawnet.docs.flows.main.mlp.tasks.Mnist;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

/**
 * Continual Learning на MNIST: обучение на классах 0–6, затем дообучение
 * на 7, 8, 9 тремя способами — Naive, LoRA, EWC.
 *
 * <p>База (0–6) обучается один раз и сохраняется в
 * {@code model/mnist/base06.model}. Повторные запуски её загружают.
 * Сценарии (Naive/LoRA/EWC) не сохраняются — только логи.
 */
@Slf4j
public class MnistContinualLearning {

    // ==================== helpers ====================

    private static List<Sample> filterClasses(List<Sample> samples, int... classes) {
        Set<Integer> set = new HashSet<>();
        for (int c : classes) set.add(c);
        List<Sample> out = new ArrayList<>();
        for (Sample s : samples) {
            if (set.contains(argmax(s.getTargets()))) out.add(s);
        }
        return out;
    }

    private static int argmax(float[] v) {
        int best = 0;
        for (int i = 1; i < v.length; i++) if (v[i] > v[best]) best = i;
        return best;
    }

    /** Точность модели на выборке. */
    private static float evaluate(Model model, List<Sample> samples) {
        Accuracy acc = new Accuracy();
        acc.reset();
        for (Sample s : samples) {
            float[] y = model.forward(s.getInputs(), false);
            acc.update(y, s.getTargets());
        }
        return acc.result();
    }

    /** Архитектура MLP 784 → 256 → 128 → 10 (как в Mnist.mlp_seq). */
    private static Sequence buildBaseModel() {
        return Sequence.of(List.of(
                new Sequence.InputDto(784),
                new DenseLayer.Dto(256), new ActivationLayer.Dto(new LeakyRelu()),
                new DropoutLayer.Dto(0.2f),
                new DenseLayer.Dto(128), new ActivationLayer.Dto(new LeakyRelu()),
                new DropoutLayer.Dto(0.2f),
                new DenseLayer.Dto(10)
        ));
    }

    // ==================== Этап 1: база 0-6 ====================

    public static void trainBase06(SampleDataset<Sample> ds06, Path basePath) {
        log.info("\n=== Этап 1: обучение на классах 0-6 ===");
        Sequence model = buildBaseModel();
        new ModelTraining<Sequence, Sample>()
                .setModel(model)
                .setDataset(ds06)
                .setLoss(new SoftmaxCrossEntropy())
                .setOptimizer(new AdamW(0.001f))
                .setMaxEpoch(13)
                .setBatchSize(64)
                .setMetrics(List.of(new Accuracy()))
                .setClipNorm(-1f)
                .setPath(basePath)
                .train();
        log.info("База сохранена: {}", basePath);
    }

    /**
     * Загрузить базу 0-6, если она уже сохранена; иначе обучить с нуля.
     */
    private static Sequence loadOrTrainBase(SampleDataset<Sample> ds06,
                                            Path basePath, Path baseModelFile) {
        if (Files.isRegularFile(baseModelFile)) {
            log.info("База уже есть, загружаю: {}", baseModelFile);
            return (Sequence) Model.load(baseModelFile);
        }
        log.info("Базы нет — обучаю с нуля");
        trainBase06(ds06, basePath);
        return (Sequence) Model.load(baseModelFile);
    }

    // ==================== Сценарий А: Naive ====================

    public static void scenarioNaive(SampleDataset<Sample> ds789, Path baseModelFile,
                                     List<Sample> test06, List<Sample> test7,
                                     List<Sample> test8, List<Sample> test9) {
        log.info("\n=== Сценарий А: Naive ===");
        Sequence model = (Sequence) Model.load(baseModelFile);
        log.info("Naive: до 0-6={}, 7={}, 8={}, 9={}",
                evaluate(model, test06), evaluate(model, test7),
                evaluate(model, test8), evaluate(model, test9));

        new ModelTraining<Sequence, Sample>()
                .setModel(model)
                .setDataset(ds789)
                .setLoss(new SoftmaxCrossEntropy())
                .setOptimizer(new AdamW(0.001f))
                .setMaxEpoch(6)
                .setBatchSize(64)
                .setMetrics(List.of(new Accuracy()))
                .setClipNorm(-1f)
                .train();

        log.info("Naive: после 0-6={}, 7={}, 8={}, 9={}",
                evaluate(model, test06), evaluate(model, test7),
                evaluate(model, test8), evaluate(model, test9));
    }

    // ==================== Сценарий Б: LoRA ====================

    public static void scenarioLoRA(SampleDataset<Sample> ds789, Path baseModelFile,
                                    List<Sample> test06, List<Sample> test7,
                                    List<Sample> test8, List<Sample> test9,
                                    int rank, float alpha) {
        log.info("\n=== Сценарий Б: LoRA (rank={}, alpha={}) ===", rank, alpha);
        Sequence base = (Sequence) Model.load(baseModelFile);

        List<Layer> newLayers = new ArrayList<>();
        for (Layer l : base.layers().values()) {
            if (l instanceof DenseLayer d) {
                newLayers.add(LoRALayer.from(d, rank, alpha));
            } else {
                newLayers.add(l);
            }
        }
        Sequence loraModel = Sequence.ofLayers(newLayers);

        log.info("LoRA: до 0-6={}, 7={}, 8={}, 9={}",
                evaluate(loraModel, test06), evaluate(loraModel, test7),
                evaluate(loraModel, test8), evaluate(loraModel, test9));

        new ModelTraining<Sequence, Sample>()
                .setModel(loraModel)
                .setDataset(ds789)
                .setLoss(new SoftmaxCrossEntropy())
                .setOptimizer(new AdamW(0.001f))
                .setMaxEpoch(6)
                .setBatchSize(64)
                .setMetrics(List.of(new Accuracy()))
                .setClipNorm(-1f)
                .setRegularizers(List.of(new L2GradientRegularizer(0.1f)))
                .train();

        log.info("LoRA: после 0-6={}, 7={}, 8={}, 9={}",
                evaluate(loraModel, test06), evaluate(loraModel, test7),
                evaluate(loraModel, test8), evaluate(loraModel, test9));
    }

    // ==================== Сценарий В: EWC ====================

    public static void scenarioEWC(SampleDataset<Sample> ds789, Path baseModelFile,
                                   List<Sample> fisherSamples,
                                   List<Sample> test06, List<Sample> test7,
                                   List<Sample> test8, List<Sample> test9,
                                   float lambda) {
        log.info("\n=== Сценарий В: EWC (λ={}) ===", lambda);
        Sequence model = (Sequence) Model.load(baseModelFile);

        List<Sample> subset = fisherSamples.size() > 1000
                ? fisherSamples.subList(0, 1000)
                : fisherSamples;
        Fisher fisher = FisherInformation.compute(model, subset, new SoftmaxCrossEntropy());
        log.info("EWC: Fisher посчитан на {} примерах", subset.size());


        log.info("EWC: до 0-6={}, 7={}, 8={}, 9={}",
                evaluate(model, test06), evaluate(model, test7),
                evaluate(model, test8), evaluate(model, test9));

        new ModelTraining<Sequence, Sample>()
                .setModel(model)
                .setDataset(ds789)
                .setLoss(new SoftmaxCrossEntropy())
                .setOptimizer(new AdamW(0.001f))
                .setMaxEpoch(6)
                .setBatchSize(64)
                .setMetrics(List.of(new Accuracy()))
                .setClipNorm(-1f)
                .setRegularizers(List.of(
                        new EwcGradientRegularizer(fisher, lambda),
                        new L2GradientRegularizer(1e-4f)
                ))
                .train();

        log.info("EWC: после 0-6={}, 7={}, 8={}, 9={}",
                evaluate(model, test06), evaluate(model, test7),
                evaluate(model, test8), evaluate(model, test9));
    }


    // ==================== main ====================

    @SneakyThrows
    public static void main(String[] args) {
        log.info("\n==== Continual Learning: MNIST 0-6 → 7,8,9 ====");

        List<Sample> trainAll = Mnist.prepareDataForMnist(Path.of(
                "d:\\Work\\Project\\0files\\mnist\\mnist_train.csv"));
        List<Sample> testAll = Mnist.prepareDataForMnist(Path.of(
                "d:\\Work\\Project\\0files\\mnist\\mnist_test.csv"));

        // --- Этап 1: база 0-6 ---
        SampleDataset<Sample> ds06 = new SampleDataset<>(
                filterClasses(trainAll, 0, 1, 2, 3, 4, 5, 6),
                filterClasses(testAll,  0, 1, 2, 3, 4, 5, 6));
        Path basePath = Path.of("model/mnist/base06");
        Path baseModelFile = Path.of("model/mnist/base06.model");
        loadOrTrainBase(ds06, basePath, baseModelFile);

        // --- Подготовка данных для этапа 2 ---
        SampleDataset<Sample> ds789 = new SampleDataset<>(
                filterClasses(trainAll, 7, 8, 9),
                filterClasses(testAll,  7, 8, 9));
        List<Sample> test06 = filterClasses(testAll, 0, 1, 2, 3, 4, 5, 6);
        List<Sample> test7  = filterClasses(testAll, 7);
        List<Sample> test8  = filterClasses(testAll, 8);
        List<Sample> test9  = filterClasses(testAll, 9);
        List<Sample> fisherSamples = filterClasses(trainAll, 0, 1, 2, 3, 4, 5, 6);

        // --- Этап 2: три сценария ---
        scenarioNaive(ds789, baseModelFile, test06, test7, test8, test9);
        scenarioLoRA (ds789, baseModelFile, test06, test7, test8, test9, 4, 4f);
        scenarioEWC  (ds789, baseModelFile, fisherSamples, test06, test7, test8, test9, 1e8f);
    }
}