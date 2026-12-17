from tuning.memory import HUGE_PAGE_THRESHOLD_BYTES
from std.testing import TestSuite, assert_equal, assert_true

from solver.huge_pages import (
    HUGE_PAGE_SIZE,
    copy_huge,
    huge_page_interior,
    make_huge_list,
    reserve_huge,
    reserve_huge_growth,
    resize_huge,
)


def test_huge_page_interior_alignment() raises:
    comptime page = UInt(HUGE_PAGE_SIZE)

    # Below threshold or null base returns empty range.
    var s0, l0 = huge_page_interior(UInt(0), 8 * HUGE_PAGE_SIZE)
    assert_equal(s0, UInt(0))
    assert_equal(l0, 0)

    var s1, l1 = huge_page_interior(page, HUGE_PAGE_THRESHOLD_BYTES - 1)
    assert_equal(s1, UInt(0))
    assert_equal(l1, 0)

    # Exact 2 MiB-aligned 4 MiB buffer covers the whole 4 MiB.
    var s2, l2 = huge_page_interior(page * UInt(3), 2 * HUGE_PAGE_SIZE)
    assert_equal(s2, page * UInt(3))
    assert_equal(l2, 2 * HUGE_PAGE_SIZE)

    # Unaligned 4 MiB buffer covers strictly the interior 2 MiB page.
    var unaligned = page * UInt(3) + UInt(4096)
    var s3, l3 = huge_page_interior(unaligned, 2 * HUGE_PAGE_SIZE)
    assert_equal(s3, page * UInt(4))
    assert_equal(l3, HUGE_PAGE_SIZE)
    assert_true(s3 >= unaligned)
    assert_true(s3 + UInt(l3) <= unaligned + UInt(2 * HUGE_PAGE_SIZE))

    # Threshold disabled (<= 0) returns empty range.
    var s4, l4 = huge_page_interior(page, 4 * HUGE_PAGE_SIZE, threshold=0)
    assert_equal(s4, UInt(0))
    assert_equal(l4, 0)


def test_huge_list_helpers_small_and_large() raises:
    # Small buffers (below threshold) work identically.
    var small = make_huge_list(16, 3.5)
    assert_equal(len(small), 16)
    assert_equal(small[0], 3.5)
    assert_equal(small[15], 3.5)

    # Large buffer (>= 4 MiB: 1M Float64 = 8 MiB) initializes cleanly.
    var large = make_huge_list(1_048_576, 1.25)
    assert_equal(len(large), 1_048_576)
    assert_equal(large[0], 1.25)
    assert_equal(large[524_288], 1.25)
    assert_equal(large[1_048_575], 1.25)

    var copied = copy_huge(large)
    assert_equal(len(copied), len(large))
    assert_equal(copied[0], 1.25)
    assert_equal(copied[1_048_575], 1.25)

    # reserve_huge and resize_huge handle repeated growth.
    var grown: List[Int32] = []
    reserve_huge(grown, 1_500_000)
    assert_true(grown.capacity() >= 1_500_000)
    resize_huge(grown, 1_500_000, Int32(-7))
    assert_equal(len(grown), 1_500_000)
    assert_equal(grown[0], Int32(-7))
    assert_equal(grown[1_499_999], Int32(-7))

    # resize_huge grows geometrically like List.resize, so per-instance growth stays amortized.
    var amortized: List[Float64] = []
    resize_huge(amortized, 1000, 0.0)
    var first_capacity = amortized.capacity()
    resize_huge(amortized, 1001, 0.0)
    assert_true(amortized.capacity() >= 2 * first_capacity)

    # reserve_huge_growth grows geometrically.
    var dyn: List[Int] = []
    reserve_huge_growth(dyn, 600_000)
    assert_true(dyn.capacity() >= 600_000)
    dyn.append(42)
    assert_equal(dyn[0], 42)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
