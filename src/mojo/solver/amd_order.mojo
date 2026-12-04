from std.ffi import OwnedDLHandle
from std.os import abort


def _library() raises -> OwnedDLHandle:
    # Packaged ELFs look for this private name in their adjacent lib directory.
    for name in ["libstrut_amd.so", "libamd.so.3", "libamd.so.2", "libamd.so", "libamd.dylib"]:
        try:
            return OwnedDLHandle(name)
        except:
            continue
    raise Error("AMD numbering requires the SuiteSparse AMD shared library")


def require_amd_library() raises:
    _ = _library()


def amd_order(adjacency: List[List[Int]]) -> List[Int]:
    var count = len(adjacency)
    if count == 0:
        return []
    var columns: List[Int32] = [0]
    var rows = List[Int32](capacity=1)
    for neighbors in adjacency:
        for neighbor in neighbors:
            rows.append(Int32(neighbor))
        columns.append(Int32(len(rows)))
    var permutation = List[Int32](length=count, fill=0)
    try:
        var library = _library()
        var status = library.call["amd_order", Int32](
            Int32(count),
            columns.unsafe_ptr(),
            rows.unsafe_ptr(),
            permutation.unsafe_ptr(),
            Int(0),
            Int(0),
        )
        if status < 0:
            abort("SuiteSparse AMD failed to order the model graph")
    except error:
        abort(String(error))

    var order: List[Int] = []
    for entry in permutation:
        order.append(Int(entry))
    return order^
