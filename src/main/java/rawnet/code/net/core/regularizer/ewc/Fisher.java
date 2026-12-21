package rawnet.code.net.core.regularizer.ewc;

import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * Результат подсчёта матрицы Фишера: {@code fisher} + {@code thetaStar}.
 *
 * <p>Ключи — как в {@link rawnet.code.net.model.Model#layers()}:
 * {@code Sequence} → {@code "layer" + index}, {@code Functional} →
 * {@code node.name}. Значение — массив матриц (та же форма и порядок,
 * что {@link rawnet.code.net.layers.Layer#gradientArrays()} и
 * {@link rawnet.code.net.layers.Layer#weightArrays()}).
 *
 * <p><b>Неизменяемость.</b> Карты оборачиваются в
 * {@link Collections#unmodifiableMap} — снаружи нельзя добавить/удалить
 * ключи. Массивы внутри — <b>не</b> копируются (для производительности);
 * вызывающий не должен их модифицировать.
 */
public final class Fisher {

    private final Map<String, float[][][]> fisher;
    private final Map<String, float[][][]> thetaStar;

    /**
     * @param fisher    диагональ Фишера по ключам слоёв (ключ → массив матриц);
     *                  не {@code null}
     * @param thetaStar снимок весов в момент подсчёта (ключ → массив матриц);
     *                  не {@code null}
     */
    public Fisher(Map<String, float[][][]> fisher,
                  Map<String, float[][][]> thetaStar) {
        if (fisher == null)    throw new IllegalArgumentException("fisher == null");
        if (thetaStar == null) throw new IllegalArgumentException("thetaStar == null");
        this.fisher    = Collections.unmodifiableMap(new LinkedHashMap<>(fisher));
        this.thetaStar = Collections.unmodifiableMap(new LinkedHashMap<>(thetaStar));
    }

    /** @return диагональ Фишера по ключам слоёв (unmodifiable) */
    public Map<String, float[][][]> fisher() { return fisher; }

    /** @return снимок весов в момент подсчёта (unmodifiable) */
    public Map<String, float[][][]> thetaStar() { return thetaStar; }

    /**
     * Записать {@code fisher} + {@code thetaStar} в поток.
     *
     * <p>Формат: для каждой из двух карт — {@code int size}, затем для
     * каждой записи — {@code UTF key}, {@code int arraysCount}, для каждого
     * массива — {@code int rows}, для каждой строки — {@code int cols} +
     * {@code cols} float-ов.
     */
    public void write(DataOutputStream out) throws IOException {
        writeMap(out, fisher);
        writeMap(out, thetaStar);
    }

    /**
     * Прочитать {@code Fisher} из потока (обратно {@link #write}).
     *
     * @throws IOException при ошибке чтения
     */
    public static Fisher read(DataInputStream in) throws IOException {
        Map<String, float[][][]> f = readMap(in);
        Map<String, float[][][]> t = readMap(in);
        return new Fisher(f, t);
    }

    private static void writeMap(DataOutputStream out,
                                 Map<String, float[][][]> m) throws IOException {
        out.writeInt(m.size());
        for (Map.Entry<String, float[][][]> e : m.entrySet()) {
            out.writeUTF(e.getKey());
            float[][][] arrs = e.getValue();
            out.writeInt(arrs.length);
            for (float[][] mat : arrs) {
                out.writeInt(mat.length);
                for (float[] row : mat) {
                    out.writeInt(row.length);
                    for (float v : row) out.writeFloat(v);
                }
            }
        }
    }

    private static Map<String, float[][][]> readMap(DataInputStream in) throws IOException {
        int n = in.readInt();
        Map<String, float[][][]> m = new LinkedHashMap<>();
        for (int k = 0; k < n; k++) {
            String key = in.readUTF();
            int arrCount = in.readInt();
            float[][][] arrs = new float[arrCount][][];
            for (int i = 0; i < arrCount; i++) {
                int rows = in.readInt();
                arrs[i] = new float[rows][];
                for (int r = 0; r < rows; r++) {
                    int cols = in.readInt();
                    arrs[i][r] = new float[cols];
                    for (int c = 0; c < cols; c++) arrs[i][r][c] = in.readFloat();
                }
            }
            m.put(key, arrs);
        }
        return m;
    }
}