package rawnet.code.autogradnet;

import org.junit.jupiter.api.Test;
import rawnet.code.autogradnet.tensor.Tensor;

import java.util.Arrays;

import static org.junit.jupiter.api.Assertions.*;

class TensorTest {

    // ==================== базовое ====================

    @Test
    void create_zeros_and_get_set() {
        Tensor t = Tensor.zeros(2, 3);
        assertEquals(2, t.rank());
        assertEquals(6, t.size());
        for (int i = 0; i < 2; i++)
            for (int j = 0; j < 3; j++)
                assertEquals(0f, t.get(i, j), 0f);

        t.set(7f, 1, 2);
        assertEquals(7f, t.get(1, 2), 0f);
        assertEquals(0f, t.get(0, 0), 0f);
    }

    @Test
    void create_from_array_copies_data() {
        float[] src = {1, 2, 3, 4, 5, 6};
        Tensor t = Tensor.of(src, 2, 3);
        src[0] = 999f;
        assertEquals(1f, t.get(0, 0), 0f);   // копия, не алиас
    }

    @Test
    void create_mismatched_shape_throws() {
        assertThrows(IllegalArgumentException.class,
                () -> Tensor.of(new float[]{1, 2, 3}, 2, 2));
    }

    @Test
    void scalar_is_rank1() {
        Tensor s = Tensor.scalar(5f);
        assertEquals(1, s.rank());
        assertEquals(1, s.size());
        assertEquals(5f, s.get(0), 0f);
    }

    @Test
    void get_out_of_bounds_throws() {
        Tensor t = Tensor.zeros(2, 3);
        assertThrows(ArrayIndexOutOfBoundsException.class, () -> t.get(2, 0));
        assertThrows(ArrayIndexOutOfBoundsException.class, () -> t.get(0, 3));
        assertThrows(ArrayIndexOutOfBoundsException.class, () -> t.get(-1, 0));
        assertThrows(ArrayIndexOutOfBoundsException.class, () -> t.get(0));  // мало индексов
    }

    // ==================== contiguous ====================

    @Test
    void fresh_tensor_is_contiguous() {
        assertTrue(Tensor.zeros(2, 3, 4).isContiguous());
        assertTrue(Tensor.scalar(1f).isContiguous());
        assertTrue(Tensor.zeros(5).isContiguous());
    }

    // ==================== transpose ====================

    @Test
    void transpose_2d_works() {
        // [[1,2,3],[4,5,6]] -> [[1,4],[2,5],[3,6]]
        Tensor t = Tensor.of(new float[]{1, 2, 3, 4, 5, 6}, 2, 3);
        Tensor tt = t.transpose();
        assertEquals(3, tt.shape()[0]);
        assertEquals(2, tt.shape()[1]);

        assertEquals(1f, tt.get(0, 0), 0f);
        assertEquals(4f, tt.get(0, 1), 0f);
        assertEquals(2f, tt.get(1, 0), 0f);
        assertEquals(5f, tt.get(1, 1), 0f);
        assertEquals(3f, tt.get(2, 0), 0f);
        assertEquals(6f, tt.get(2, 1), 0f);
    }

    @Test
    void transpose_twice_returns_original() {
        Tensor t = Tensor.of(new float[]{1, 2, 3, 4, 5, 6}, 2, 3);
        Tensor t2 = t.transpose().transpose();
        assertArrayEquals(t.shape(), t2.shape());
        assertArrayEquals(t.strides(), t2.strides());
        for (int i = 0; i < 2; i++)
            for (int j = 0; j < 3; j++)
                assertEquals(t.get(i, j), t2.get(i, j), 0f);
    }

    @Test
    void transpose_is_not_contiguous() {
        Tensor t = Tensor.of(new float[]{1, 2, 3, 4, 5, 6}, 2, 3);
        assertFalse(t.transpose().isContiguous());
    }

    @Test
    void transpose_non_2d_throws() {
        assertThrows(IllegalStateException.class, () -> Tensor.zeros(2, 3, 4).transpose());
        assertThrows(IllegalStateException.class, () -> Tensor.zeros(5).transpose());
    }

    @Test
    void transpose_shares_buffer() {
        // изменение через transpose видно в оригинале (тот же буфер)
        Tensor t = Tensor.of(new float[]{1, 2, 3, 4, 5, 6}, 2, 3);
        Tensor tt = t.transpose();
        tt.set(99f, 0, 1);   // tt[0][1] == t[1][0]
        assertEquals(99f, t.get(1, 0), 0f);
    }

    // ==================== slice ====================

    @Test
    void slice_axis0() {
        // [[1,2,3],[4,5,6],[7,8,9]] — берём строки 1..2 (не включая 3)
        Tensor t = Tensor.of(new float[]{1, 2, 3, 4, 5, 6, 7, 8, 9}, 3, 3);
        Tensor s = t.slice(0, 1, 3);
        assertEquals(2, s.shape()[0]);
        assertEquals(3, s.shape()[1]);
        assertEquals(4f, s.get(0, 0), 0f);
        assertEquals(9f, s.get(1, 2), 0f);
    }

    @Test
    void slice_axis1() {
        // берём столбцы 0..1 (не включая 2) — т.е. первые два столбца
        Tensor t = Tensor.of(new float[]{1, 2, 3, 4, 5, 6}, 2, 3);
        Tensor s = t.slice(1, 0, 2);
        assertEquals(2, s.shape()[0]);
        assertEquals(2, s.shape()[1]);
        assertEquals(1f, s.get(0, 0), 0f);
        assertEquals(2f, s.get(0, 1), 0f);
        assertEquals(4f, s.get(1, 0), 0f);
        assertEquals(5f, s.get(1, 1), 0f);
    }

    @Test
    void slice_vector() {
        Tensor t = Tensor.of(new float[]{10, 20, 30, 40}, 4);
        Tensor s = t.slice(0, 1, 3);
        assertEquals(2, s.size());
        assertEquals(20f, s.get(0), 0f);
        assertEquals(30f, s.get(1), 0f);
    }

    @Test
    void slice_bad_args_throw() {
        Tensor t = Tensor.zeros(2, 3);
        assertThrows(IllegalArgumentException.class, () -> t.slice(2, 0, 1));   // axis >= rank
        assertThrows(IllegalArgumentException.class, () -> t.slice(0, -1, 1));
        assertThrows(IllegalArgumentException.class, () -> t.slice(0, 0, 3));    // end > shape[0]
        assertThrows(IllegalArgumentException.class, () -> t.slice(0, 2, 2));    // start >= end
    }

    @Test
    void slice_shares_buffer() {
        Tensor t = Tensor.of(new float[]{1, 2, 3, 4}, 2, 2);
        Tensor s = t.slice(0, 1, 2);   // вторая строка
        s.set(99f, 0, 0);
        assertEquals(99f, t.get(1, 0), 0f);
    }

    // ==================== broadcastTo ====================

    @Test
    void broadcast_vector_to_matrix() {
        // [10, 20, 30] (shape [3]) -> [2, 3]
        Tensor v = Tensor.of(new float[]{10, 20, 30}, 3);
        Tensor b = v.broadcastTo(2, 3);
        assertEquals(2, b.shape()[0]);
        assertEquals(3, b.shape()[1]);
        assertEquals(10f, b.get(0, 0), 0f);
        assertEquals(10f, b.get(1, 0), 0f);
        assertEquals(30f, b.get(0, 2), 0f);
        assertEquals(30f, b.get(1, 2), 0f);
    }

    @Test
    void broadcast_scalar_to_matrix() {
        Tensor s = Tensor.scalar(10f);
        Tensor b = s.broadcastTo(2, 3);
        for (int i = 0; i < 2; i++)
            for (int j = 0; j < 3; j++)
                assertEquals(10f, b.get(i, j), 0f);
    }

    @Test
    void broadcast_matrix_with_leading_one() {
        // [1, 3] -> [4, 3]
        Tensor m = Tensor.of(new float[]{1, 2, 3}, 1, 3);
        Tensor b = m.broadcastTo(4, 3);
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 3; j++)
                assertEquals(j + 1f, b.get(i, j), 0f);
    }

    @Test
    void broadcast_zero_strides() {
        // broadcast-вью: stride по растянутой оси == 0
        Tensor v = Tensor.of(new float[]{10, 20, 30}, 3);
        Tensor b = v.broadcastTo(2, 3);
        assertArrayEquals(new int[]{0, 1}, b.strides());
    }

    @Test
    void broadcast_incompatible_throws() {
        Tensor a = Tensor.zeros(2, 3);
        assertThrows(IllegalArgumentException.class, () -> a.broadcastTo(4, 4));
    }

    @Test
    void broadcast_shares_buffer() {
        Tensor v = Tensor.of(new float[]{10, 20, 30}, 3);
        Tensor b = v.broadcastTo(2, 3);
        v.set(99f, 1);   // v[1] = 99
        assertEquals(99f, b.get(0, 1), 0f);
        assertEquals(99f, b.get(1, 1), 0f);
    }

    // ==================== reshape ====================

    @Test
    void reshape_contiguous() {
        Tensor t = Tensor.of(new float[]{1, 2, 3, 4, 5, 6}, 2, 3);
        Tensor r = t.reshape(3, 2);
        assertEquals(3, r.shape()[0]);
        assertEquals(2, r.shape()[1]);
        assertEquals(1f, r.get(0, 0), 0f);
        assertEquals(2f, r.get(0, 1), 0f);
        assertEquals(3f, r.get(1, 0), 0f);
        assertEquals(6f, r.get(2, 1), 0f);
    }

    @Test
    void reshape_non_contiguous_throws() {
        Tensor t = Tensor.of(new float[]{1, 2, 3, 4, 5, 6}, 2, 3).transpose();
        assertThrows(IllegalStateException.class, () -> t.reshape(6));
    }

    @Test
    void reshape_wrong_size_throws() {
        Tensor t = Tensor.zeros(2, 3);
        assertThrows(IllegalArgumentException.class, () -> t.reshape(2, 2));
    }

    // ==================== contiguous ====================

    @Test
    void contiguous_returns_this_if_already() {
        Tensor t = Tensor.zeros(2, 3);
        assertSame(t, t.contiguous());
    }

    @Test
    void contiguous_of_transposed() {
        // transpose не contiguous -> contiguous() создаёт копию в row-major
        Tensor t = Tensor.of(new float[]{1, 2, 3, 4, 5, 6}, 2, 3);
        Tensor tt = t.transpose();
        assertFalse(tt.isContiguous());
        Tensor c = tt.contiguous();
        assertTrue(c.isContiguous());
        // проверяем значения: c == transpose(t) в правильном порядке
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 2; j++)
                assertEquals(tt.get(i, j), c.get(i, j), 0f);
        // и это уже другой буфер
        c.set(999f, 0, 0);
        assertEquals(1f, t.get(0, 0), 0f);   // t не изменился
    }

    // ==================== unbroadcast ====================

    @Test
    void unbroadcast_vector_sum() {
        // grad формы [2, 3] -> target [3]: суммируем по оси 0
        Tensor g = Tensor.of(new float[]{1, 2, 3, 4, 5, 6}, 2, 3);
        Tensor u = g.unbroadcast(new int[]{3});
        assertEquals(3, u.size());
        assertEquals(5f, u.get(0), 0f);   // 1 + 4
        assertEquals(7f, u.get(1), 0f);   // 2 + 5
        assertEquals(9f, u.get(2), 0f);   // 3 + 6
    }

    @Test
    void unbroadcast_scalar_sum() {
        // grad [2,3] -> scalar [1]: сумма всех
        Tensor g = Tensor.of(new float[]{1, 2, 3, 4, 5, 6}, 2, 3);
        Tensor u = g.unbroadcast(new int[]{1});
        assertEquals(21f, u.get(0), 0f);
    }

    @Test
    void unbroadcast_identity() {
        // если формы совпадают — копия (суммировать нечего)
        Tensor g = Tensor.of(new float[]{1, 2, 3}, 3);
        Tensor u = g.unbroadcast(new int[]{3});
        for (int i = 0; i < 3; i++) assertEquals(g.get(i), u.get(i), 0f);
    }

    // ==================== utils ====================

    @Test
    void broadcastShape_rules() {
        assertArrayEquals(new int[]{4, 3}, Tensor.broadcastShape(new int[]{4, 3}, new int[]{3}));
        assertArrayEquals(new int[]{2, 3, 4}, Tensor.broadcastShape(new int[]{2, 1, 4}, new int[]{3, 4}));
        assertArrayEquals(new int[]{5}, Tensor.broadcastShape(new int[]{5}, new int[]{1}));
        assertArrayEquals(new int[]{2, 3}, Tensor.broadcastShape(new int[]{2, 3}, new int[]{}));
    }

    @Test
    void canonical_strides_row_major() {
        assertArrayEquals(new int[]{6, 2, 1}, Tensor.canonicalStrides(new int[]{2, 3, 2}));
        assertArrayEquals(new int[]{1}, Tensor.canonicalStrides(new int[]{5}));
    }
}