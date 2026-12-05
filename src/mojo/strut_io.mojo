from std.os import mkdir
from std.os.path import dirname, realpath
from std.pathlib import Path
from std.python import PythonObject
from std.stat import S_ISREG
from std.sys.arg import argv

from json_native import (
    JsonDocument,
    JsonNode,
    JsonObjectEntry,
    JsonValueTag,
    load_json_native as load_json_document_native,
)


struct CaseSourceInfo(ImplicitlyCopyable, Movable):
    var json_path: String
    var case_dir: String

    def __init__(out self):
        self.json_path = ""
        self.case_dir = ""

    def __init__(out self, json_path: String, case_dir: String):
        self.json_path = json_path
        self.case_dir = case_dir


struct NativeCaseDocument(Movable):
    var doc: JsonDocument
    var source_info: CaseSourceInfo

    def __init__(out self):
        self.doc = JsonDocument()
        self.source_info = CaseSourceInfo()


def arg_value(args: Span[StaticString, ImmStaticOrigin], name: String) -> String:
    for i in range(len(args) - 1):
        if String(args[i]) == name:
            return String(args[i + 1])
    return ""


def py_len(obj: PythonObject) raises -> Int:
    return Int(obj.__len__())


def read_text_native(path: String) raises -> String:
    return Path(path).read_text()


def make_output_dir(path: String) raises:
    if path == "" or Path(path).is_dir():
        return
    make_output_dir(dirname(path))
    try:
        mkdir(path)
    except e:
        if not Path(path).is_dir():
            raise e


def output_file_path(directory: Path, filename: String) -> Path:
    # Preserve absolute recorder output paths accepted by the input schema.
    if filename.startswith("/"):
        return Path(filename)
    return directory / filename


@fieldwise_init
struct RecorderFileStamp(ImplicitlyCopyable, Movable):
    var size: Int
    var device: Int
    var inode: Int
    var changed_ns: Int

    def same_file(self, other: Self) -> Bool:
        return (
            self.size >= 0
            and other.size >= 0
            and (self.device == other.device and self.inode == other.inode)
        )

    def unchanged(self, other: Self) -> Bool:
        return (
            self.same_file(other)
            and self.size == other.size
            and self.changed_ns == other.changed_ns
        )


def recorder_file_stamp(path: Path) -> RecorderFileStamp:
    try:
        var info = path.stat()
        if S_ISREG(info.st_mode):
            return RecorderFileStamp(
                info.st_size, info.st_dev, info.st_ino, info.st_ctimespec.as_nanoseconds()
            )
    except:
        pass
    return RecorderFileStamp(-1, 0, 0, 0)


def load_json_native(path: String) raises -> JsonDocument:
    return load_json_document_native(path)


def _append_cache_block(mut out: String, value: String):
    out += String(len(value.as_bytes()))
    out += "\n"
    out += value
    out += "\n"


def _read_cache_line(text: String, position: Int) raises -> Tuple[String, Int]:
    var bytes = text.as_bytes()
    var start = position
    var end = position
    while end < len(bytes) and bytes[end] != Byte(ord("\n")):
        end += 1
    if end >= len(bytes):
        raise Error("invalid native input cache: truncated line")
    return (
        String(StringSpan(unsafe_from_utf8=bytes[start:end])),
        end + 1,
    )


def _read_cache_block(text: String, position: Int, block_len: Int) raises -> Tuple[String, Int]:
    var bytes = text.as_bytes()
    if block_len < 0:
        raise Error("invalid native input cache: negative block length")
    var block_start = position
    var block_end = block_start + block_len
    if block_end > len(bytes):
        raise Error("invalid native input cache: truncated block")
    if block_end >= len(bytes) or bytes[block_end] != Byte(ord("\n")):
        raise Error("invalid native input cache: missing block terminator")
    return (
        String(StringSpan(unsafe_from_utf8=bytes[block_start:block_end])),
        block_end + 1,
    )


def _next_tab_field(line: String, field_start: Int) -> Tuple[String, Int]:
    var bytes = line.as_bytes()
    var start = field_start
    var end = field_start
    while end < len(bytes) and bytes[end] != Byte(ord("\t")):
        end += 1
    var next = end
    if next < len(bytes) and bytes[next] == Byte(ord("\t")):
        next += 1
    return (
        String(StringSpan(unsafe_from_utf8=bytes[start:end])),
        next,
    )


def _case_source_from_path(path: String) raises -> CaseSourceInfo:
    var resolved = realpath(Path(path))
    return CaseSourceInfo(resolved, dirname(resolved))


def case_source_from_path(path: String) raises -> CaseSourceInfo:
    return _case_source_from_path(path)


def write_json_cache(path: String, doc: JsonDocument, source_info: CaseSourceInfo) raises:
    var serialized = String("STRUT_JSON_CACHE_V1\n")
    _append_cache_block(serialized, source_info.json_path)
    _append_cache_block(serialized, source_info.case_dir)
    serialized += String(doc.root_index) + "\n"
    serialized += String(len(doc.nodes)) + "\n"
    for i in range(len(doc.nodes)):
        var node = doc.nodes[i]
        serialized += (
            String(node.tag)
            + "\t"
            + String(node.start)
            + "\t"
            + String(node.end)
            + "\t"
            + String(Int(node.bool_value))
            + "\t"
            + String(Int(node.number_is_integer))
            + "\t"
            + String(node.child_offset)
            + "\t"
            + String(node.child_count)
            + "\t"
            + String(len(node.text_value.as_bytes()))
            + "\n"
        )
        serialized += node.text_value
        serialized += "\n"
    serialized += String(len(doc.object_entries)) + "\n"
    for i in range(len(doc.object_entries)):
        var entry = doc.object_entries[i]
        serialized += (
            String(entry.value_index)
            + "\t"
            + String(entry.key_offset)
            + "\t"
            + String(len(entry.key.as_bytes()))
            + "\n"
        )
        serialized += entry.key
        serialized += "\n"
    serialized += String(len(doc.array_items)) + "\n"
    for i in range(len(doc.array_items)):
        serialized += String(doc.array_items[i]) + "\n"
    Path(path).write_text(serialized)


def load_json_cache(path: String) raises -> NativeCaseDocument:
    var serialized = Path(path).read_text()
    var position = 0
    var (magic, next_position) = _read_cache_line(serialized, position)
    position = next_position
    if magic != "STRUT_JSON_CACHE_V1":
        raise Error("invalid native input cache magic")

    var (json_path_len_line, json_path_len_position) = _read_cache_line(serialized, position)
    position = json_path_len_position
    var (json_path, json_path_position) = _read_cache_block(
        serialized, position, Int(json_path_len_line)
    )
    position = json_path_position
    var (case_dir_len_line, case_dir_len_position) = _read_cache_line(serialized, position)
    position = case_dir_len_position
    var (case_dir, case_dir_position) = _read_cache_block(
        serialized, position, Int(case_dir_len_line)
    )
    position = case_dir_position

    var source_info = CaseSourceInfo(json_path, case_dir)
    if source_info.json_path == "":
        source_info = _case_source_from_path(path)
    elif source_info.case_dir == "":
        source_info.case_dir = _case_source_from_path(source_info.json_path).case_dir

    var doc = JsonDocument()
    var (root_line, root_position) = _read_cache_line(serialized, position)
    position = root_position
    doc.root_index = Int(root_line)
    var (node_count_line, node_count_position) = _read_cache_line(serialized, position)
    position = node_count_position
    for _ in range(Int(node_count_line)):
        var (node_line, node_position) = _read_cache_line(serialized, position)
        position = node_position
        var field_position = 0
        var (tag_field, tag_position) = _next_tab_field(node_line, field_position)
        field_position = tag_position
        var (start_field, start_position) = _next_tab_field(node_line, field_position)
        field_position = start_position
        var (end_field, end_position) = _next_tab_field(node_line, field_position)
        field_position = end_position
        var (bool_field, bool_position) = _next_tab_field(node_line, field_position)
        field_position = bool_position
        var (number_integer_field, number_integer_position) = _next_tab_field(
            node_line, field_position
        )
        field_position = number_integer_position
        var (child_offset_field, child_offset_position) = _next_tab_field(node_line, field_position)
        field_position = child_offset_position
        var (child_count_field, child_count_position) = _next_tab_field(node_line, field_position)
        field_position = child_count_position
        var (text_len_field, _) = _next_tab_field(node_line, field_position)
        var (text_value, text_position) = _read_cache_block(
            serialized, position, Int(text_len_field)
        )
        position = text_position

        var node = JsonNode()
        node.tag = Int(tag_field)
        node.start = Int(start_field)
        node.end = Int(end_field)
        node.bool_value = Int(bool_field) != 0
        node.number_is_integer = Int(number_integer_field) != 0
        node.child_offset = Int(child_offset_field)
        node.child_count = Int(child_count_field)
        node.text_value = text_value
        if node.tag == JsonValueTag.Number and node.text_value.byte_length() > 0:
            node.number_value = atof(StringSpan(node.text_value))
        doc.nodes.append(node)
    var (entry_count_line, entry_count_position) = _read_cache_line(serialized, position)
    position = entry_count_position
    for _ in range(Int(entry_count_line)):
        var (entry_line, entry_position) = _read_cache_line(serialized, position)
        position = entry_position
        var field_position = 0
        var (value_index_field, value_index_position) = _next_tab_field(entry_line, field_position)
        field_position = value_index_position
        var (key_offset_field, key_offset_position) = _next_tab_field(entry_line, field_position)
        field_position = key_offset_position
        var (key_len_field, _) = _next_tab_field(entry_line, field_position)
        var (key, key_position) = _read_cache_block(serialized, position, Int(key_len_field))
        position = key_position
        doc.object_entries.append(
            JsonObjectEntry(key, Int(value_index_field), Int(key_offset_field))
        )
    var (array_count_line, array_count_position) = _read_cache_line(serialized, position)
    position = array_count_position
    for _ in range(Int(array_count_line)):
        var (item_line, item_position) = _read_cache_line(serialized, position)
        position = item_position
        doc.array_items.append(Int(item_line))
    var loaded = NativeCaseDocument()
    loaded.doc = doc^
    loaded.source_info = source_info
    return loaded^


def load_case_document(
    input_path: String, input_bin_path: String, write_input_bin_path: String
) raises -> NativeCaseDocument:
    var sources = 0
    if input_path != "":
        sources += 1
    if input_bin_path != "":
        sources += 1
    if sources > 1:
        raise Error("use only one of --input or --input-bin")
    if input_path == "" and input_bin_path == "":
        raise Error("missing --input or --input-bin")
    if input_bin_path != "":
        var loaded = load_json_cache(input_bin_path)
        if write_input_bin_path != "":
            write_json_cache(write_input_bin_path, loaded.doc, loaded.source_info)
        return loaded^
    var source_info = _case_source_from_path(input_path)
    var doc = load_json_document_native(input_path)
    if write_input_bin_path != "":
        write_json_cache(write_input_bin_path, doc, source_info)
    var loaded = NativeCaseDocument()
    loaded.doc = doc^
    loaded.source_info = source_info
    return loaded^


def parse_args() raises -> (
    Tuple[String, String, String, String, String, String, Bool, Bool, String, Bool]
):
    var args = argv()
    var input_path = arg_value(args, "--input")
    var input_bin_path = arg_value(args, "--input-bin")
    var write_input_bin_path = arg_value(args, "--write-input-bin")
    var output_path = arg_value(args, "--output")
    var batch_path = arg_value(args, "--batch")
    var profile_path = arg_value(args, "--profile")
    var compute_only = False
    var session = False
    var backend = ""
    var explain_backend = False
    for i in range(len(args)):
        var option = String(args[i])
        if option == "--compute-only":
            compute_only = True
        elif option == "--session":
            session = True
        elif option == "--explain-backend":
            explain_backend = True
        elif option == "--backend" or option.startswith("--backend="):
            if backend != "":
                raise Error("--backend can only be supplied once")
            if option == "--backend":
                if i + 1 >= len(args):
                    raise Error("--backend requires one value: cpu, gpu, or auto")
                backend = String(args[i + 1])
            else:
                backend = String(StringSlice(unsafe_from_utf8=option.as_bytes()[10:]))
            if backend == "":
                raise Error("--backend requires one value: cpu, gpu, or auto")
            if backend != "cpu" and backend != "gpu" and backend != "auto":
                raise Error("--backend must be cpu, gpu, or auto")
    return (
        input_path,
        input_bin_path,
        write_input_bin_path,
        output_path,
        batch_path,
        profile_path,
        compute_only,
        session,
        backend,
        explain_backend,
    )
